"""Reproduce historical comparisons. 'current' denotes the original ResNet baseline."""
from __future__ import annotations
import argparse,random,time
from concurrent.futures import ProcessPoolExecutor
from game.card_rules import CardRules,FULL_DECK_COUNTS,env_to_ranks
from game.state import GameState
from scripts.compare_classic import OfflineRouter
from utils.config_loader import load_config
ROUTER=None

def model_paths(variant):
    if variant not in ("current", "hybrid_wp"):
        raise ValueError(variant)
    paths = {"landlord": "models/douzero/resnet_landlord.ckpt"}
    for role in ("landlord_up", "landlord_down"):
        paths[role] = (f"models/douzero/resnet_{role}.ckpt" if variant == "current"
                       else f"models/douzero_official/douzero_WP/{role}.ckpt")
    return paths

def setup(variant):
 global ROUTER
 cfg=load_config('config').strategy
 cfg['endgame']['enabled']=False
 cfg['timing']['turn_hard_limit_s']=60.0
 cfg['engine']['douzero']['model_paths']=model_paths(variant)
 cfg.update(teammate_protection=True, down_partner_review=False, up_partner_review=False,
            partner_last_card=False)
 ROUTER=OfflineRouter(cfg)
 ROUTER.pressure_review=False; ROUTER.cover_finish=False; ROUTER.engine_timeout_s=30.0; ROUTER.cache={}
 if not all(ROUTER.engine.is_ready(r) for r in ('landlord','landlord_up','landlord_down')): raise RuntimeError(ROUTER.engine_load_errors)

def play(job):
 seed, variant = job
 ROUTER.cache={}
 deck=[r for r,c in FULL_DECK_COUNTS.items() for _ in range(c)]; random.Random(seed).shuffle(deck)
 hands=[deck[i:i+17] for i in (0,17,34)]; bottom=deck[51:]; landlord=0; seats=('me','right','left'); states=[GameState() for _ in range(3)]
 for i,st in enumerate(states): st.initialize_round(hands[i]+bottom if i==landlord else hands[i],seats[(landlord-i)%3],bottom)
 for turn in range(162):
  actor=(landlord+turn)%3; st=states[actor]; legal=CardRules.generate_legal_moves(st.my_hand_env,st.get_rival_move_env()); move=ROUTER.decide_play(st).cards_env
  if not CardRules.is_legal_move(move,legal): raise RuntimeError((seed,turn,st.my_role,move))
  if len(move)==len(st.my_hand_env): return seed,int(actor!=landlord),turn+1
  for i,ob in enumerate(states): ob.record_play(seats[(actor-i)%3],env_to_ranks(move),source='hybrid_compare')
 raise RuntimeError('limit')

def main():
 p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=200);p.add_argument('--seed',type=int,default=1020000);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
 for variant in ('current','hybrid_wp'):
  t=time.time();w=0;turns=0
  with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(variant,)) as pool:
   for seed,win,tr in pool.map(play,[(s,variant) for s in range(a.seed,a.seed+a.games)],chunksize=2):w+=win;turns+=tr
  print(variant,'farmer_team_win',w,a.games,round(w/a.games,4),'avg_turns',round(turns/a.games,2),'sec',round(time.time()-t,1),flush=True)
if __name__=='__main__':main()
