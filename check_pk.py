import argparse
from pathlib import Path
from evaluate import check

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='本地格式检查；不替代教师脚本')
    for name in ('input','output','mapping'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args(); result=check(args.input,args.output,args.mapping)
    print(f'PASS: {len(result)} rows; ids, labels, confidence, latency, metadata')
