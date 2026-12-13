import argparse,time
from drift_detection import detect
from tft_model import train
def check():
    result=detect();print(result,flush=True)
    if result['trigger']: train()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--interval',type=int,default=86400);a=p.parse_args()
    while True:
        check()
        if not a.watch:break
        time.sleep(a.interval)
