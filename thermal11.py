import threading,subprocess,time
ready=threading.Event()
def monitor():
    cooling=False
    while True:
        try:
            v=max(map(int,subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits']).split()))
            if v>=78:
                if not cooling:print('COOLDOWN',v,flush=True)
                cooling=True
            if v<=71:cooling=False
            if cooling:ready.clear()
            else:ready.set()
        except Exception:ready.clear()
        time.sleep(1)
def start():
    threading.Thread(target=monitor,daemon=True).start()
    wait_safe()
def wait_safe():
    ready.wait()
