"""Compare a candidate engine only for one farmer seat against current opponents."""
from __future__ import annotations
import argparse,random,time
from concurrent.futures import ProcessPoolExecutor
from game.card_rules import CardRules,FULL_DECK_COUNTS,env_to_ranks
from game.state import GameState
from strategy.engine_adapter import DouZeroAdapter
from utils.config_loader import load_config
CAND=None; BASE=None; ACTOR=1

def setup(variant,actor):
 global CAND,BASE,ACTOR; ACTOR=actor
 cfg=load_config('config').strategy; BASE=DouZeroAdapter(cfg['engine']['douzero']['model_paths'],device='cpu')
 if variant=='current': CAND=BASE
 else:
  base=f'models/douzero_official/{variant.replace("_farmer", "")}'
  if variant.endswith('_farmer'):
   CAND=DouZeroAdapter({'landlord':cfg['engine']['douzero']['model_paths']['landlord'],
                        'landlord_up':f'{base}/landlord_up.ckpt',
                        'landlord_down':f'{base}/landlord_down.ckpt'},device='cpu')
  else:
   CAND=DouZeroAdapter({r:f'{base}/{r}.ckpt' for r in ('landlord','landlord_up','landlord_down')},device='cpu')
 if not all(x.is_ready(r) for x in (CAND,BASE) for r in ('landlord','landlord_up','landlord_down')): raise RuntimeError((CAND.load_errors,BASE.load_errors))

def play(seed):
 deck=[r for r,c in FULL_DECK_COUNTS.items() for _ in range(c)]; random.Random(seed).shuffle(deck)
 hands=[deck[i:i+17] for i in (0,17,34)]; bottom=deck[51:]; landlord=0; seats=('me','right','left'); states=[GameState() for _ in range(3)]
 for i,st in enumerate(states): st.initialize_round(hands[i]+bottom if i==landlord else hands[i],seats[(landlord-i)%3],bottom)
 for turn in range(162):
  actor=(landlord+turn)%3; st=states[actor]; legal=CardRules.generate_legal_moves(st.my_hand_env,st.get_rival_move_env()); eng=CAND if actor==ACTOR else BASE; move=eng.act(st.to_douzero_infoset(),legal)[0]
  if not CardRules.is_legal_move(move,legal): raise RuntimeError((seed,turn,st.my_role,move))
  if len(move)==len(st.my_hand_env): return seed,int(actor!=landlord),turn+1
  for i,ob in enumerate(states): ob.record_play(seats[(actor-i)%3],env_to_ranks(move),source='model_compare')
 raise RuntimeError('limit')

def main():
 p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=200);p.add_argument('--seed',type=int,default=1010000);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
 for actor in (1,2):
  for variant in ('current','douzero_ADP_farmer','douzero_WP_farmer','douzero_ADP','douzero_WP','170048000'):
   t=time.time();w=0;turns=0
   with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(variant,actor)) as pool:
    for seed,win,tr in pool.map(play,range(a.seed,a.seed+a.games),chunksize=2):w+=win;turns+=tr
   print('actor',actor,variant,'farmer_win',w,a.games,round(w/a.games,4),'avg_turns',round(turns/a.games,2),'sec',round(time.time()-t,1),flush=True)
if __name__=='__main__':main()
