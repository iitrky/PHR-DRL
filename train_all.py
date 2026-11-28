import sys, pickle, json
from run import train
name=sys.argv[1]; eps=int(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 0
ag,h=train(name,episodes=eps,T=20,seed=seed,log=True)
tag=name.replace('/','').replace(' ','_')
pickle.dump(ag,open(f'models/{tag}_s{seed}.pkl','wb'))
json.dump(h,open(f'models/{tag}_s{seed}_hist.json','w'),default=float)
