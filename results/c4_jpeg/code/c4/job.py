import subprocess,sys
p=subprocess.Popen(["bash","/content/job.sh"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace")
for l in p.stdout:
    if "%|" not in l: print(l,end="",flush=True)
p.wait()
