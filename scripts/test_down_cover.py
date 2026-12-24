"""Test an emergency cover rule for landlord_down."""
from __future__ import annotations
import argparse, random
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks
from game.state import GameState
from scripts import compare_classic as sim

def setup(): sim.setup()

def run(job):
    seed, mode = job; router=sim.router; router.cache={}; router.teammate_protection=True
    deck=[r for r,c in FULL_DECK_COUNTS.items() for _ in range(c)]; random.Random(seed).shuffle(deck)
    hands=[deck[i:i+17] for i in (0,17,34)]; bottom=deck[51:]; landlord=0; seats=('me','right','left')
    states=[GameState() for _ in range(3)]
    for i,st in enumerate(states): st.initialize_round(hands[i]+bottom if i==landlord else hands[i], seats[(landlord-i)%3], bottom)
    overrides=0
    for t in range(162):
        actor=(landlord+t)%3; st=states[actor]; legal=CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        if actor==1:
            d=router.decide_play(st); move=d.cards_env
            threat=(st.my_role=='landlord_down' and st.get_last_non_pass_seat()==st.landlord_seat
                    and bool(st.get_rival_move_env()) and st.num_cards_left[st.landlord_seat] <= int(mode.replace('cover','')) if mode.startswith('cover') else 0
                    and not move)
            if threat:
                ranked=router.engine.rank_actions(st.to_douzero_infoset(), legal)
                nonempty=[x for x in ranked if x[0]]
                if nonempty:
                    move=list(nonempty[0][0]); overrides+=1
        else: move=router.engine.act(st.to_douzero_infoset(),legal)[0]
        if not CardRules.is_legal_move(move,legal): raise RuntimeError((actor,move))
        if len(move)==len(st.my_hand_env): return seed, mode, int(actor!=0), overrides
        for i,ob in enumerate(states): ob.record_play(seats[(actor-i)%3], env_to_ranks(move))
    raise RuntimeError('limit')

def main():
 p=argparse.ArgumentParser(); p.add_argument('--deals',type=int,default=120); p.add_argument('--seed',type=int,default=960000); p.add_argument('--workers',type=int,default=4); a=p.parse_args()
 modes=('current','cover4','cover6'); jobs=[(a.seed+n,m) for m in modes for n in range(a.deals)]; total=Counter(); over=Counter()
 with ProcessPoolExecutor(a.workers,initializer=setup) as pool:
  for n,(seed,mode,w,o) in enumerate(pool.map(run,jobs,chunksize=2),1): total[(mode,'g')]+=1; total[(mode,'w')]+=w; over[mode]+=o
 for m in modes: print(m,total[m,'w'],total[m,'g'],round(total[m,'w']/total[m,'g'],4),'overrides',over[m])
if __name__=='__main__': main()
