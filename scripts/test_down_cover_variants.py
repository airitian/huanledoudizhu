"""Test farmer-down cover variants."""
from __future__ import annotations
import argparse,random
from concurrent.futures import ProcessPoolExecutor
from game.card_rules import CardRules,FULL_DECK_COUNTS,env_to_ranks,get_move_type
from game.state import GameState
from scripts import compare_classic as sim

def setup():sim.setup()
def run(job):
 seed,mode=job; router=sim.router; router.cache={}; router.teammate_protection=True
 deck=[r for r,c in FULL_DECK_COUNTS.items() for _ in range(c)]; random.Random(seed).shuffle(deck)
 hands=[deck[i:i+17] for i in (0,17,34)]; bottom=deck[51:]; seats=('me','right','left'); states=[GameState() for _ in range(3)]
 for i,st in enumerate(states): st.initialize_round(hands[i]+bottom if i==0 else hands[i], seats[-i%3], bottom)
 over=0
 for t in range(162):
  actor=t%3; st=states[actor]; legal=CardRules.generate_legal_moves(st.my_hand_env,st.get_rival_move_env())
  if actor==1:
   d=router.decide_play(st); move=d.cards_env
   lim=2 if mode.endswith('2') else 3 if mode.endswith('3') else 4
   if mode!='current' and st.get_last_non_pass_seat()==st.landlord_seat and st.get_rival_move_env() and st.num_cards_left[st.landlord_seat]<=lim and not move:
    ranked=router.engine.rank_actions(st.to_douzero_infoset(),legal); ne=[(m,s) for m,s in ranked if m]
    if ne:
     if mode.startswith('min'):
      move=min((list(m),s) for m,s in ne if len(m)==min(len(x[0]) for x in ne))[0]
     elif mode.startswith('single'):
      ss=[(m,s) for m,s in ne if len(m)==1]
      move=list(ss[0][0] if ss else ne[0][0])
     else: move=list(ne[0][0])
     over+=1
  else: move=router.engine.act(st.to_douzero_infoset(),legal)[0]
  if not CardRules.is_legal_move(move,legal): raise RuntimeError((actor,move))
  if len(move)==len(st.my_hand_env): return seed,mode,int(actor!=0),over
  for i,ob in enumerate(states): ob.record_play(seats[(actor-i)%3],env_to_ranks(move))
 raise RuntimeError('limit')
def main():
 p=argparse.ArgumentParser();p.add_argument('--deals',type=int,default=120);p.add_argument('--seed',type=int,default=970000);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 modes=['current','top2','top3','top4','min2','min3','min4','single2','single3','single4'];tot={m:[0,0,0] for m in modes}
 with ProcessPoolExecutor(a.workers,initializer=setup) as pool:
  for seed,mode,w,o in pool.map(run,[(a.seed+n,m) for m in modes for n in range(a.deals)],chunksize=2): tot[mode][0]+=w;tot[mode][1]+=1;tot[mode][2]+=o
 for m in modes: print(m,tot[m][0],tot[m][1],round(tot[m][0]/tot[m][1],4),'over',tot[m][2])
if __name__=='__main__':main()
