# Quick Start: BYU Supercomputer

A short guide to running research jobs on BYU's Office of Research Computing (ORC) systems. The supercomputer is shared: use the login system for setup and file management, and Slurm compute jobs for substantial computation.

## 1. Request access

Request an ORC account at [rc.byu.edu/account/create](https://rc.byu.edu/account/create/). BYU students need a CFS-track faculty sponsor. Set up ORC's two-factor authentication before logging in; this is separate from BYU Duo. Account approvals typically take a few business days.

## 2. Connect

From Terminal (macOS/Linux) or PowerShell (Windows), connect using your BYU ORC username:

```bash
ssh YOUR_USERNAME@ssh.rc.byu.edu
```

Complete the password and two-factor prompts. If you're new to command-line access, ORC has a [Linux tutorial](https://rc.byu.edu/documentation/unix-tutorial/). You can also use [Open OnDemand](https://ondemand.rc.byu.edu/) in a browser to manage files, submit jobs, and launch supported interactive apps.

## 3. Put your code and data in the right place

- Keep code and important files in your home directory (`/home/YOUR_USERNAME`); home is backed up.
- Use scratch (`~/nobackup/autodelete`) for temporary, active-work data. Scratch is **not backed up** and unused files are automatically deleted after 12 weeks.
- Transfer files with `scp` for simple copies, or use Globus for large datasets. Example from your local computer:

```bash
scp my_script.py YOUR_USERNAME@ssh.rc.byu.edu:/home/YOUR_USERNAME/
```

See ORC's [storage](https://rc.byu.edu/wiki/?id=Storage) and [file transfer](https://rc.byu.edu/wiki/?id=Transferring+Files) guides before moving large datasets.

## 4. Prepare your software

On the login system, navigate to your project and check which software modules are available:

```bash
cd ~/my_project
module avail
```

Load the software modules your program needs with `module load MODULE_NAME`. You can also set up a Python virtual environment in your project directory. Avoid running long or compute-intensive programs directly on the login system; use it for editing, setup, and lightweight checks.

## 5. Create and submit a Slurm job

Save a shell script such as `run.sh` in your project directory. Request an appropriate amount of time, memory, and CPU/GPU resources for your program; all Slurm jobs need time and memory requests.

```bash
#!/bin/bash
#SBATCH --job-name=my-run
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out

cd "$HOME/my_project"
# Load required modules or activate your environment here
python my_script.py
```

Create the output directory, then submit the job:

```bash
mkdir -p logs
sbatch run.sh
```

For a GPU program, request a GPU in the script (for example, add `#SBATCH --gpus=1`) and make sure the software and hardware are compatible. Request only resources your program actually uses. The [Slurm documentation](https://rc.byu.edu/wiki/?id=Slurm) and [job script generator](https://rc.byu.edu/documentation/slurm/script-generator) can help choose settings. Availability and limits vary by system and account.

## 6. Check progress and retrieve results

```bash
squeue -u "$USER"      # See your queued and running jobs
sacct -j JOB_ID         # Check job status/accounting after it runs
```

Read the output file under `logs/` to diagnose errors and find program output. After the job finishes, copy results back to your computer with `scp` or use Open OnDemand. Save important results somewhere backed up; scratch is temporary.

## Important reminders

- Jobs may wait in the queue; a submission is not an immediate allocation.
- Do not run substantial workloads on login nodes. Submit them with `sbatch` (or use an interactive allocation for testing/debugging).
- Keep requests realistic and follow ORC's acceptable-use and data-storage policies.
- For current instructions, hardware, software, or help, use the [ORC website](https://rc.byu.edu/), [compute resources page](https://rc.byu.edu/documentation/resources), or contact [rcsupport@byu.edu](mailto:rcsupport@byu.edu).
