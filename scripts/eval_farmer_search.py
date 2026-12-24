"""Evaluate farmer short-line candidate search with hybrid WP models."""
from __future__ import annotations
import argparse,random,time
from concurrent.futures import ProcessPoolExecutor
from game.card_rules import CardRules,FULL_DECK_COUNTS,env_to_ranks
from game.state import GameState
from scripts.compare_classic import OfflineRouter
from strategy.farmer_search import choose_short_line
from utils.config_loader import load_config
ROUTER=None; SEARCH=False

def setup(search):
 global ROUTER,SEARCH; SEARCH=search
 cfg=load_config('config').strategy; cfg['engine']['douzero']['model_paths']['landlord_up']='models/douzero_official/douzero_WP/landlord_up.ckpt'; cfg['engine']['douzero']['model_paths']['landlord_down']='models/douzero_official/douzero_WP/landlord_down.ckpt'; cfg['endgame']['enabled']=False
 ROUTER=OfflineRouter(cfg); ROUTER.pressure_review=False; ROUTER.cover_finish=False; ROUTER.cache={}

def play(seed):
 ROUTER.cache={}; deck=[r for r,c in FULL_DECK_COUNTS.items() for _ in range(c)]; random.Random(seed).shuffle(deck); hands=[deck[i:i+17] for i in (0,17,34)]; bottom=deck[51:]; landlord=0; seats=('me','right','left'); states=[GameState() for _ in range(3)]
 for i,st in enumerate(states): st.initialize_round(hands[i]+bottom if i==landlord else hands[i],seats[(landlord-i)%3],bottom)
 for turn in range(162):
  actor=turn%3; st=states[actor]; legal=CardRules.generate_legal_moves(st.my_hand_env,st.get_rival_move_env()); ranked=ROUTER.predict(st,legal,rank=True,apply_rerank=False)
  if SEARCH and st.my_role in ('landlord_up','landlord_down'): move=choose_short_line(st,ranked)[0]
  else: move=ranked[0][0]
  if not CardRules.is_legal_move(move,legal): raise RuntimeError((seed,turn,move))
  if len(move)==len(st.my_hand_env): return int(actor!=landlord)
  for i,ob in enumerate(states): ob.record_play(seats[(actor-i)%3],env_to_ranks(move),source='search_compare')
 raise RuntimeError('limit')

def main():
 p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=300);p.add_argument('--seed',type=int,default=1030000);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
 for search in (False,True):
  t=time.time();w=0
  with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(search,)) as pool:
   for x in pool.map(play,range(a.seed,a.seed+a.games),chunksize=2):w+=x
  print('search',search,'farmer_team_win',w,a.games,round(w/a.games,4),'sec',round(time.time()-t,1),flush=True)
if __name__=='__main__':main()
