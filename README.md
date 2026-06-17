# whisper Dictation Utility

![whisper UI](screenshot.png)

A lightweight local dictation utility using `faster-whisper`.

## Requirements
- NVIDIA GPU (NVIDIA RTX PRO 2000 detected)
- CUDA 11+ and cuDNN 8/9 binaries (handled automatically by the virtual environment)
- Python 3.10+

## Usage
1. Open a terminal in this folder.
2. Run the utility:
   ```powershell
   .\venv\Scripts\python.exe dictate.py
   ```
3. Wait for the "whisper" window to show "Status: Ready".
4. **Hold `Ctrl + Alt`** while speaking. The window will turn red and status will change to "Recording...".
5. **Release `Ctrl + Alt`** to transcribe. The text will be typed out and copied to your clipboard automatically.
6. **History**: You can see recent snippets in the history list and click the 📋 button to re-copy them.
7. **Close the window** to exit the program.

## Shortcuts
You can create a project-local shortcut by running:
```powershell
powershell.exe -ExecutionPolicy Bypass -File create_shortcut.ps1
```
The shortcut will be created in the `build/` folder as `whisper.lnk`.

## Building a standalone executable
The build is driven by `whisper.spec` and works on any platform:
```bash
python build.py
```
The result is a self-contained folder at `dist/whisper/` (`whisper.exe` on Windows).
On Windows you can use the convenience wrapper instead:
```powershell
powershell.exe -ExecutionPolicy Bypass -File build_executable.ps1
```
PyInstaller must be installed in the active environment (`pip install pyinstaller`).

## Configuration
Settings live in a `config.json` file created automatically on first run. You do
**not** need to edit the source code. The file is located at:

- **Windows:** `%LOCALAPPDATA%\whisper-dictation\config.json`
- **macOS:** `~/Library/Application Support/whisper-dictation/config.json`
- **Linux:** `~/.config/whisper-dictation/config.json`

Options:
- `model_size`: `"tiny"`, `"base"`, `"small"`, `"medium"`, `"large-v3"` (default `"large-v3"`)
- `device`: `"auto"` (detect GPU, fall back to CPU), `"cuda"`, or `"cpu"`
- `compute_type`: `"auto"`, `"float16"`, `"int8"`, `"int8_float16"`, `"float32"`
- `hotkey`: activation keys, e.g. `"ctrl+alt"`
- `beam_size`: decoding beam width (default `5`)
- `language`: `null` to auto-detect, or a code like `"en"`

## Custom vocabulary & command mode (experimental)
Whisper cannot be restricted to a fixed word list at decode time, so two
data-driven post-processing layers handle this instead. Both read JSON files
created automatically in the same `whisper-dictation` folder as `config.json`.

**Custom terms** (`vocab.json`) — for domain words and product names Whisper
doesn't know (e.g. `Joule X`, `mJoule`, `TRL`, `Profrac`). The terms are used to
soft-bias the model, and a `corrections` map rewrites known mishearings to the
canonical spelling (e.g. `"jewel ex"` → `"Joule X"`). Add your own under
`terms` and `corrections`.

**Command mode** (`commands.json`) — use the **Dictation / Command** toggle in
the window to switch modes. In Command mode an utterance is fuzzy-matched
against the allowed `commands` list; if it clears `threshold` (0–100) the
canonical command text is typed, otherwise nothing is typed. This effectively
limits recognition to your command set.

## Logs
If something goes wrong, a rotating log is written next to the config file
(`whisper.log` in the same `whisper-dictation` folder). Attach it when reporting issues.
