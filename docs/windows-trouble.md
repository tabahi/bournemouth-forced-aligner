# Windows Setup & Troubleshooting for BFA

It is advised to install BFA inside a [WSL instance](https://learn.microsoft.com/en-us/windows/wsl/install) or a [Conda environment](https://anaconda.com) to avoid Windows DLL and `PATH` issues.


## Native Windows Troubleshooting

If you prefer running BFA directly on Windows without WSL or Conda, use the fixes below for common Windows issues.

### 1. `'balign' is not recognized`

If you get a `'balign' is not recognized as an internal or external command` error after running `pip install bournemouth-forced-aligner`, Windows does not know where Python stores CLI tools.

First, try **closing and reopening a new terminal**. If that does not work, you can either run BFA directly via Python or add Python's `Scripts` folder to your Windows `PATH`:

#### Quick Workaround (No Setup Required)
Replace `balign` with `python -m bournemouth_aligner.cli` in any command:
```powershell
python -m bournemouth_aligner.cli --help
```

#### Permanent Fix: Add Python `Scripts` to Windows `PATH`

1. **Find your Python `Scripts` folder path** by running this in PowerShell or Command Prompt:
   ```powershell
   python -c "import sysconfig; print(sysconfig.get_path('scripts'))"
   ```
   *(Example output: `C:\Users\User123\AppData\Local\Python\pythoncore-3.15-64\Scripts`)*

   > **Note:** If you installed Python without administrator privileges, run `python -m site --user-base` instead and append `\Scripts` to the printed path.

2. **Add the path to Windows Environment Variables:**
   * Press the **Windows Key**, type **`env`**, and select **Edit the system environment variables**.
   * Click **Environment Variables...** at the bottom right.
   * Under **User variables** (top section), select **`Path`** and click **Edit...**.
   * Click **New** and paste the `Scripts` folder path you copied in Step 1.
   * Click **OK** on all three windows to save.

3. **Restart your terminal** (close and reopen Command Prompt, PowerShell, or VS Code) so Windows loads the updated `PATH`. You can now run `balign --help` directly.

---

### 2. `OSError: [WinError 4551] An Application Control policy has blocked this file`

On clean Windows 11 installs, **Smart App Control** is enabled by default and may block unsigned PyTorch DLL files (such as `shm.dll`).

If you are on a personal Windows 11 PC:
1. Press the **Windows Key**, type **Smart App Control**, and press **Enter** (or go to **Windows Security** -> **App & browser control** -> **Smart App Control settings**).
2. Select **Off** and restart your terminal.

> **Warning:** On Windows 11, once Smart App Control is turned **Off**, it cannot be turned back on without resetting or reinstalling Windows (Windows Defender Antivirus will still remain active). If you do not want to disable it, use the **WSL Setup** above instead.

---

### 3. `An attempt was made to access a socket in a way forbidden by its access permissions` (`balign --web`)

This error occurs when port `7860` is already in use or blocked by Windows.

1. **Close existing BFA instances:** Make sure you do not already have `balign --web` running in another terminal window or background process (`Ctrl + C` in the active terminal to stop it, or end any lingering `python.exe` processes in Task Manager).
2. **Use a different port:** If you want to run multiple instances or if another application is using port `7860`, pass a different port number using `--port` (e.g., `balign --web --port 8080`).
3. **Reset Windows reserved ports (if nothing is using `7860`):** Windows occasionally reserves port ranges for Hyper-V/WSL. Open PowerShell as Administrator and run:
   ```powershell
   net stop winnat
   net start winnat
   ```


---

## Recommended: Quick Setup via WSL (Debian)

If you can't get it running on Windows, the easier route will be to install [Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/install).

### 1. Install WSL with Debian on Windows
Open **PowerShell as Administrator** (Right-click Start -> **Terminal (Admin)**) and run:
```powershell
wsl --install -d Debian
```

Or if you prefer Ubuntu (bit heavier)
`wsl --install -d Ubuntu
`

**Restart your computer** when prompted. After rebooting, a **Debian** terminal window will open automatically and ask you to create a Linux username and password.

### 2. Install BFA Inside Debian
To open your Debian terminal at any time, search for **Debian** (or Ubuntu if you installed Ubuntu instead) in the **Windows Start Menu**, select **Debian** from the **Windows Terminal** dropdown (`v`), or run `wsl -d Debian` in PowerShell.

Once inside your Debian terminal, install Python, `venv`, and `ffmpeg`, then install BFA:
```bash
sudo apt update && sudo apt install -y python3 python3-venv python3-pip ffmpeg
python3 -m venv ~/bfa-env
source ~/bfa-env/bin/activate
pip install bournemouth-forced-aligner
```


### 3. Run BFA
Verify your installation or launch the web interface (accessible from your normal Windows browser at `http://localhost:7860`):
```bash
balign --help
balign --web
```
*(Note: Whenever you open a new Debian terminal later, run `source ~/bfa-env/bin/activate` first to activate your environment).*

---
