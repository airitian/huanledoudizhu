"""Compare current ResNet and official DouZero checkpoints in pure self-play."""
from __future__ import annotations
import argparse,random,time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from game.card_rules import CardRules,FULL_DECK_COUNTS,env_to_ranks
from game.state import GameState
from strategy.engine_adapter import DouZeroAdapter
from utils.config_loader import load_config
ENGINE=None

def setup(variant):
 global ENGINE
 if variant=='current':
  cfg=load_config('config').strategy; ENGINE=DouZeroAdapter(cfg['engine']['douzero']['model_paths'],device='cpu')
 else:
  base=f'models/douzero_official/{variant}'
  ENGINE=DouZeroAdapter({r:f'{base}/{r}.ckpt' for r in ('landlord','landlord_up','landlord_down')},device='cpu')
 if not all(ENGINE.is_ready(r) for r in ('landlord','landlord_up','landlord_down')): raise RuntimeError(ENGINE.load_errors)

def play(seed):
 deck=[r for r,c in FULL_DECK_COUNTS.items() for _ in range(c)]; random.Random(seed).shuffle(deck)
 hands=[deck[i:i+17] for i in (0,17,34)]; bottom=deck[51:]; landlord=seed%3; seats=('me','right','left'); states=[GameState() for _ in range(3)]
 for i,st in enumerate(states): st.initialize_round(hands[i]+bottom if i==landlord else hands[i],seats[(landlord-i)%3],bottom)
 for turn in range(162):
  actor=(landlord+turn)%3; st=states[actor]; legal=CardRules.generate_legal_moves(st.my_hand_env,st.get_rival_move_env()); move=ENGINE.act(st.to_douzero_infoset(),legal)[0]
  if not CardRules.is_legal_move(move,legal): raise RuntimeError((seed,turn,st.my_role,move))
  if len(move)==len(st.my_hand_env): return seed, int((actor==landlord)), st.my_role, turn+1
  for i,ob in enumerate(states): ob.record_play(seats[(actor-i)%3],env_to_ranks(move),source='model_compare')
 raise RuntimeError('limit')

def main():
 p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=200);p.add_argument('--seed',type=int,default=1000000);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
 for variant in ('current','douzero_ADP','douzero_WP','170048000'):
  t=time.time(); wins=0; turns=0; role=Counter()
  with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(variant,)) as pool:
   for seed,w,r,turns_i in pool.map(play,range(a.seed,a.seed+a.games),chunksize=2): wins+=w;turns+=turns_i;role[r]+=1
  print(variant,'landlord_win',wins,a.games,round(wins/a.games,4),'avg_turns',round(turns/a.games,2),'winner_roles',dict(role),'sec',round(time.time()-t,1),flush=True)
if __name__=='__main__':main()
