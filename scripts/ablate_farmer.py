"""Ablate farmer-side router rules on paired fixed-landlord deals."""
from __future__ import annotations
import argparse, random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks
from game.state import GameState
from scripts import compare_classic as sim

ROLES={1:'landlord_down',2:'landlord_up'}

def setup():
    sim.setup()

def run(job):
    seed, actor_idx, mode = job
    router=sim.router; router.cache={}
    router.bomb_control = mode not in ('no_bomb','engine')
    router.exit_guard = mode not in ('no_exit','engine')
    router.pressure_review = mode not in ('no_pressure','engine')
    router.cover_finish = mode not in ('no_cover','engine')
    router.hold_bombs = False
    router.teammate_protection = mode not in ('no_teammate','engine')
    deck=[r for r,c in FULL_DECK_COUNTS.items() for _ in range(c)]
    random.Random(seed).shuffle(deck)
    hands=[deck[i:i+17] for i in (0,17,34)]; bottom=deck[51:]; landlord=0; seats=('me','right','left')
    states=[GameState() for _ in range(3)]
    for i,st in enumerate(states):
        ok=st.initialize_round(hands[i]+bottom if i==landlord else hands[i], seats[(landlord-i)%3], bottom)
        if not ok: raise RuntimeError(st.desync_reason)
    source_counts=Counter()
    for t in range(162):
        actor=(landlord+t)%3; st=states[actor]
        legal=CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        if actor==actor_idx:
            if mode=='engine':
                move=router.engine.act(st.to_douzero_infoset(),legal)[0]; source='engine'
            else:
                d=router.decide_play(st); move=d.cards_env; source=d.source
            source_counts[source]+=1
        else:
            move=router.engine.act(st.to_douzero_infoset(),legal)[0]
        if not CardRules.is_legal_move(move,legal): raise RuntimeError((actor,move))
        if len(move)==len(st.my_hand_env):
            win=int(actor_idx!=0 and actor!=0)
            return seed, actor_idx, mode, win, dict(source_counts)
        for i,ob in enumerate(states):
            if not ob.record_play(seats[(actor-i)%3], env_to_ranks(move)): raise RuntimeError(ob.desync_reason)
    raise RuntimeError('limit')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--deals',type=int,default=120); p.add_argument('--seed',type=int,default=950000); p.add_argument('--workers',type=int,default=4); p.add_argument('--out',default='')
    a=p.parse_args(); modes=('engine','current','no_bomb','no_exit','no_pressure','no_cover','no_teammate')
    jobs=[(a.seed+n, role, mode) for role in (1,2) for mode in modes for n in range(a.deals)]
    totals=Counter(); sources={}
    with ProcessPoolExecutor(a.workers,initializer=setup) as pool:
      for n,row in enumerate(pool.map(run,jobs,chunksize=2),1):
        seed,role,mode,w,src=row; totals[(role,mode,'games')]+=1; totals[(role,mode,'wins')]+=w
        for k,v in src.items(): sources[(role,mode,k)]=sources.get((role,mode,k),0)+v
        if n%200==0: print('done',n,'/',len(jobs),flush=True)
    for role in (1,2):
      print('ROLE',ROLES[role])
      for mode in modes:
        g=totals[(role,mode,'games')]; w=totals[(role,mode,'wins')]
        ss={k:v for (r,m,k),v in sources.items() if r==role and m==mode}
        print(mode,w,g,round(w/g,4),ss)
if __name__=='__main__': main()
