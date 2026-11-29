# How to run the lab

Two ways. **Google Colab is the normal one**: nothing to install, and it works
on any machine. The local way is for students who already have Python running
and prefer to work offline.

---

## A. Google Colab — the normal way

You need a Google account. Nothing else.

### 1. Open the notebook

Click this link:

**[Open the lab in Colab](https://colab.research.google.com/github/philippenghe/X2A_DrugSynergies/blob/main/TD_synergies.ipynb)**

Colab opens in your browser with the notebook already loaded.

### 2. Allow the notebook to run

A warning appears: *"This notebook was not authored by Google"*. Click
**Run anyway**. Every notebook that comes from GitHub shows this message.

### 3. Save your own copy — do this before you start

Go to **File > Save a copy in Drive**.

This step matters. Until you do it, you are looking at a read-only view of the
repository, and your work is saved nowhere. After it, a copy lives in your own
Google Drive and everything you type is kept. Work in that copy; its name
starts with "Copy of".

### 4. Run the first cell

Click the first cell with code in it, then press **Shift + Enter**, or click
the play button on its left.

The cell downloads the lab files and loads the libraries. It takes a few
seconds and prints `cloned from https://github.com/...`. You do not need to
install anything.

### 5. Work through the notebook

Go down the notebook cell by cell. Read the text cells; run the code cells
with Shift + Enter, in order.

Five code cells are not complete. In these cells, the lines marked `# TODO`
tell you what to write. There are eight tasks, from `TODO 1` to `TODO 4c`.
Two of them are in the same cell. Write your code before you run the cell.
The notebook explains what each task must do, and part 2 has a test cell that
tells you whether your network is correct before you train it.

If a cell fails, read the last line of the error first. It usually names the
problem.

### 6. At the end

Your copy is already in your Google Drive. There is nothing to send and
nothing to save.

---

## B. On your own machine

Use this way only if Python already works on your computer.

Put the project in a folder that **no cloud service synchronizes**. Google
Drive, OneDrive and Dropbox folders are not correct. A Python environment
holds thousands of files. The synchronization of these files is very slow,
and it can fail.

On Windows, OneDrive usually synchronizes your `Documents` folder. Thus the
commands below use your home folder, which OneDrive does not synchronize.

### 1. Get the files

There are two ways. The first way needs git. To know if you have git, type
`git --version`: a version number is the answer if you have it.

**Way 1, with git.** Open a terminal, then give these commands:

```
cd ~                  # or the folder where you want the project
git clone https://github.com/philippenghe/X2A_DrugSynergies.git
cd X2A_DrugSynergies
```

These three commands are the same on Windows, macOS and Linux.

`git clone` makes the project folder in the directory where you are. The
first command decides which directory this is. `~` is your home folder. Any
other folder is correct, if no cloud service synchronizes it. Keep this terminal
for all the next steps, and go directly to step 3.

**Way 2, without git.** On the repository page, click the green **Code**
button, then **Download ZIP**. Unzip the archive into an **empty** folder.

Windows proposes a folder that has the name of the archive. Accept it. Then
open this folder: you can find a second folder with the same name inside it.
The files of the lab are in that second folder. Your terminal must be in the
folder that holds `TD_synergies.ipynb`, and not above it.

### 2. Open a terminal in that folder

Do step 2 only after way 2. After way 1, your terminal is already correct.

On Windows, Shift + right-click inside the folder, then *Open PowerShell
window here*. On macOS or Linux, open a terminal and `cd` into the folder.

The terminal must be **inside** the folder that holds `TD_synergies.ipynb`.
Type `dir` on Windows, or `ls` elsewhere: you should see the notebook listed.
If you do not, you are in the wrong place and the next commands will fail.

### 3. Install what is missing

The lab needs four libraries only: numpy, pandas, matplotlib and torch. Read
the two ways below. Take way A if it applies to you.

#### Way A — you already use Jupyter

Do not install anything yet. First look at what you have. Your terminal must
be in the folder of the lab: you cannot do this step before step 1. Give this
command:

```
python check_install.py
```

**If every step is `OK`, you have everything. Install nothing.** Go to
step 5. The command also gives you the time of each step, which tells you
how fast your machine is for this lab.

**If the first step fails**, the message names the library that is absent.
Install that library only, and then give the command again.

Two tools can install it: conda and pip. **Use the tool that installed your
other libraries.** To know which tool this is, give this command:

```
conda list numpy
```

Look at the end of the line for numpy:

- the line ends with `pypi` — your libraries come from pip;
- the line does not end with `pypi` — they come from conda;
- `conda` is not a command on your machine — you have no conda, thus pip.

**With conda:**

```
conda install conda-forge::<name of the library>
```

For torch, the name of the conda package is `pytorch-cpu`, and not `torch`.
Thus the command is `conda install conda-forge::pytorch-cpu`. The command
`conda install torch` fails, because no package has this name.

conda needs some minutes to find a correct set of packages. If it cannot, or
if the command gives errors, use way B.

**With pip:**

```
python -m pip install <name of the library>
```

For torch, the name of the pip package is `torch`.

#### Why you must not mix the two tools

Libraries from conda and libraries from pip can each bring their own copy of
a file with the name `libiomp5md.dll`. This file shares the work between the
processors. Two copies of it in one process stop the notebook at the first
figure, with the message `OMP: Error #15`.

No setting repairs this. If it happens to you, do way B: a new environment
holds one set of libraries only, from one source.

#### Way B — you do not have Jupyter, or way A does not work

Make a new environment, and install the four libraries in it. Give one
command at a time. Do not join two commands with `&&`: PowerShell does not
accept this.

On **Windows**, in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On **macOS** or **Linux**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

After the second command, the prompt starts with `(.venv)`. If it does not,
the environment is not active. Stop, and do the second command again.

The last command needs some minutes. First it prints a long list of names:
these are the packages that it installs, approximately 110 of them. Then the
line at the bottom shows the progress, and it stops for two to five minutes on
`torch`. This package is 200 MB. The installation is not blocked. Wait until
the prompt comes back.

Write `python -m pip`, and not `pip`. The two commands are not equivalent.
`python -m pip` always installs in the Python that you run. `pip` alone can
install in a different Python. If `check_install.py` tells you that numpy is
missing, this is the cause: do the two `python -m pip` commands again.

On Windows, the second command can give a message about scripts that are
disabled. Give this command, then the second command again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 4. Check that it works (after way B)

```bash
python check_install.py
```

The script loads the data, builds a network, trains it for five epochs and
times each step. If something is missing, it says which step failed. After
way A you did this already.

### 5. Start the notebook

Give this command in the same terminal:

```bash
jupyter lab TD_synergies.ipynb
```

Your browser opens, and it shows the notebook. If your browser does not open,
read the terminal: it prints an address that starts with
`http://localhost:8888/`. Copy this address into your browser.

If the command gives a message that `jupyter` is not a command, you have the
classic interface only. Then give this command:

```bash
jupyter notebook TD_synergies.ipynb
```

**Keep this terminal open while you work.** It holds the Jupyter server. If
you close the terminal, the notebook stops.

To stop Jupyter at the end, click in the terminal, then press Ctrl+C. Press it
two times if Jupyter asks you to confirm.

From here, follow steps 5 and 6 of part A. The only difference: the first cell
downloads nothing, because the files are already next to the notebook.

---

## If something goes wrong

**"Too many active sessions" on Colab.** Go to **Runtime > Manage sessions**
and stop the ones you no longer need. Closing a browser tab does not stop a
session; it keeps running for about 90 minutes.

**Colab says it has lost the connection.** The session stops after some time
without activity. Run the cells again from the first one; it takes a few
seconds to get back.

**You install again from zero, and nothing works as it should.** A terminal
keeps a virtual environment in its memory. If you delete the project folder,
the terminal still shows `(.venv)`, but the environment is not there. Close
the terminal, open a new one, and start again at step 2.

**The kernel dies, and the terminal says `OMP: Error #15`.** This is the
Anaconda problem of step 3 above. Make a new virtual environment with `pip`
only, or use Colab.

**The first cell cannot download the files.** Some networks block GitHub. The
cell then asks you for `lab_files.zip` instead. Download that file from the
repository (click it, then the download button), and select it when the cell
asks. The rest works the same way.

**A `# TODO` cell raises `NotImplementedError`.** That is the lab telling you
that this is where you write your code.

**The model trains, but the test cell in part 2 fails.** Read which of the
four checks failed. The last one, about exchanging the two drugs, means that
your forward pass is not symmetric: use the same encoder for both drugs, and
add the two results instead of putting them side by side.
