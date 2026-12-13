import argparse
from tft_model import train
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');p.add_argument('--epochs',type=int,default=3);a=p.parse_args();train(a.full,a.epochs)
