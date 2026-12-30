"""
Where BFA's aligner models come from.

One Hugging Face repository each - `Tabahi/mbfa-<group>` for the std phoneme set,
`Tabahi/CUPE-3-*` for ph66. Only `config.json` and `model.safetensors` are fetched (~55 MB), not
the training checkpoint the repository also holds for fine-tuning. huggingface_hub does the
downloading, into its own cache (`~/.cache/huggingface/hub`, moved with `$HF_HOME`); nothing is
ever written inside the installed package.

The std set's G2P models are ZerZabar's, which downloads them itself (`g2p.py`).

## The cache comes first

A file that is already in the cache is used as it is: no request to the Hub, no progress bar,
nothing printed. The network is touched only for a file that is not there yet, once. So a
model loads the same with or without a connection, and a repository that is updated on the
Hub is NOT picked up by a machine that already holds it - delete it from the cache (or pass
`revision=`) to fetch the new one.

The exception is `REPLACED`: models that a new one replaced under the same name. A cached copy
of exactly that old training run is downloaded again, once. Without a connection the old copy is
used, with a warning.

A download prints one line at `verbose >= 1` and huggingface_hub's progress bars at
`verbose >= 2`; at 0 it is silent.

## Overrides

    $BFA_MODEL_DIR   a directory of aligner models, searched before the cache and the Hub:
                     `<dir>/<name>/` holding config.json + model.safetensors
"""

import contextlib
import json
import os
import warnings

# --- aligner models -------------------------------------------------------------------------

# A model named without a namespace ('mbfa-latin') is this account's repository of that name.
HF_NAMESPACE = "Tabahi"
# What a released model is: these two files, in a Hub repository or a directory.
MODEL_FILES = ("config.json", "model.safetensors")

# repository -> the training run (`training.experiment` in config.json) that was published there
# until BFA 2.2. BFA 2.3 needs the models that replaced them.
REPLACED = {
    "Tabahi/mbfa-latin": "ma04a",
    "Tabahi/mbfa-abjad": "mp01a",
}


def repo_id_of(model_name):
    """'mbfa-latin' -> 'Tabahi/mbfa-latin'; a name that already has a namespace is kept."""
    return model_name if "/" in model_name else f"{HF_NAMESPACE}/{model_name}"


def is_model_dir(path):
    """True for a directory holding a released model (`MODEL_FILES`)."""
    return all(os.path.isfile(os.path.join(path, name)) for name in MODEL_FILES)


def model_search_dirs():
    """Directories searched for `<name>/` before the Hub: $BFA_MODEL_DIR, then `./models`."""
    return tuple(d for d in (os.environ.get("BFA_MODEL_DIR"),
                             os.path.join(os.getcwd(), "models")) if d)


def find_model(model_name):
    """A released model's directory on disk, or None. Never touches the network."""
    name = model_name.rstrip("/").split("/")[-1]
    for directory in model_search_dirs():
        candidate = os.path.join(directory, name)
        if is_model_dir(candidate):
            return candidate
    return None


def resolve_model(model_name, local_dir=None, revision=None, verbose=1):
    """
    A model name -> a path `load_extractor` can read, downloading it if it is not on disk.

    Args:
        model_name: a released model's name ('mbfa-latin'), a full Hub repository id
            ('Tabahi/mbfa-latin', or anyone's repository in the same layout), or a path that
            already exists - a release directory or a training checkpoint file.
        local_dir: download into this directory instead of the huggingface_hub cache.
        revision: a branch, tag or commit of the repository.
        verbose: 0 silent, 1 announces a download, 2 shows its progress bars.
    Raises:
        FileNotFoundError: not on disk and not downloadable, with every place that was tried.
    """
    if os.path.exists(model_name):
        return model_name
    found = find_model(model_name)
    if found is not None:
        return found

    repo_id = repo_id_of(model_name)
    try:
        path = fetch(repo_id, MODEL_FILES, revision=revision, local_dir=local_dir,
                     verbose=verbose, what=f"the model {repo_id} (~55 MB)")
    except Exception as e:
        searched = ", ".join(os.path.join(d, model_name.split("/")[-1])
                             for d in model_search_dirs())
        raise FileNotFoundError(
            f"could not obtain the model '{model_name}': it is not on disk (looked in "
            f"{searched}; set $BFA_MODEL_DIR to add a directory) and downloading "
            f"https://huggingface.co/{repo_id} failed with {type(e).__name__}: {e}. Pass "
            f"ckpt_path=... to point at a release directory or a checkpoint file "
            f"directly.") from e
    if not is_model_dir(path):
        raise FileNotFoundError(
            f"https://huggingface.co/{repo_id} is not a BFA model: it has no "
            f"{' + '.join(MODEL_FILES)}")
    if revision is None and local_dir is None and is_replaced(repo_id, path):
        path = fetch_replacement(repo_id, path, verbose=verbose)
    return path


def is_replaced(repo_id, path):
    """True if `path` holds the training run that a newer model of the same name replaced."""
    if repo_id not in REPLACED:
        return False
    with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
        training = json.load(f).get("training") or {}
    return training.get("experiment") == REPLACED[repo_id]


def fetch_replacement(repo_id, old_path, verbose=1):
    """The current model of `repo_id`, or `old_path` with a warning if it cannot be downloaded."""
    if verbose >= 1:
        print(f"The cached {repo_id} is the model of BFA 2.2, which a new one has replaced.")
    reason = "the Hugging Face Hub was not asked (offline mode)"
    try:
        path = download(repo_id, MODEL_FILES, verbose=verbose,
                        what=f"the new {repo_id} (~55 MB)")
        if is_model_dir(path) and not is_replaced(repo_id, path):
            return path
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
    warnings.warn(f"using the old {repo_id} of BFA 2.2 from the cache: its replacement could not "
                  f"be downloaded ({reason}). It will be tried again at the next load.",
                  stacklevel=2)
    return old_path


# --- the Hub --------------------------------------------------------------------------------

def cached(repo_id, names, revision=None):
    """
    The cache directory holding every one of `names` for a repository, or None if any is
    missing. Never touches the network.
    """
    from huggingface_hub import try_to_load_from_cache
    directories = set()
    for name in names:
        path = try_to_load_from_cache(repo_id, name, revision=revision)
        if not isinstance(path, str):           # None, or the "known to be absent" marker
            return None
        directories.add(os.path.dirname(path))
    return directories.pop() if len(directories) == 1 else None


def fetch(repo_id, names, revision=None, local_dir=None, verbose=1, what=None):
    """
    The directory holding `names` of a Hub repository: the cache if they are all in it,
    otherwise a download - once, and quiet unless asked (see the module docstring).
    """
    if local_dir is None:
        path = cached(repo_id, names, revision=revision)
        if path is not None:
            return path
    return download(repo_id, names, revision=revision, local_dir=local_dir, verbose=verbose,
                    what=what)


def download(repo_id, names, revision=None, local_dir=None, verbose=1, what=None):
    """`fetch` without the look into the cache: the files as they are on the Hub now."""
    if verbose >= 1:
        print(f"Downloading {what or repo_id} from the Hugging Face Hub, once ...")
    from huggingface_hub import snapshot_download
    with hub_output(shown=verbose >= 2):
        return snapshot_download(repo_id, revision=revision, local_dir=local_dir,
                                 allow_patterns=list(names))


@contextlib.contextmanager
def hub_output(shown):
    """
    huggingface_hub's own progress bars and log lines on or off for one call, then back to
    whatever they were - the caller's settings for the rest of their program are not ours.
    """
    from huggingface_hub.utils import (are_progress_bars_disabled, disable_progress_bars,
                                       enable_progress_bars, logging as hub_logging)
    bars_were_off, level_was = are_progress_bars_disabled(), hub_logging.get_verbosity()
    if shown:
        enable_progress_bars()
    else:
        disable_progress_bars()
        hub_logging.set_verbosity_error()
    try:
        yield
    finally:
        (disable_progress_bars if bars_were_off else enable_progress_bars)()
        hub_logging.set_verbosity(level_was)
