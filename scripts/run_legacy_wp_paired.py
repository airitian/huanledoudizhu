from __future__ import annotations
import argparse,csv,time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from game.card_rules import CardRules,FULL_DECK_COUNTS,env_to_ranks
from game.state import GameState
from scripts.compare_classic import OfflineRouter
from scripts.compare_hybrid_router import model_paths
from utils.config_loader import load_config
ROUTER=None

def setup(variant):
    global ROUTER
    cfg=load_config('config').strategy
    cfg['endgame']['enabled']=False
    cfg['timing']['turn_hard_limit_s']=60.0
    cfg['engine']['douzero']['model_paths']=model_paths({'legacy':'current','wp':'hybrid_wp'}[variant])
    cfg.update(teammate_protection=True, down_partner_review=False, up_partner_review=False,
               partner_last_card=False)
    ROUTER=OfflineRouter(cfg)
    ROUTER.pressure_review=False; ROUTER.cover_finish=False; ROUTER.engine_timeout_s=30.0; ROUTER.cache={}
    if not all(ROUTER.engine.is_ready(r) for r in ('landlord','landlord_up','landlord_down')):
        raise RuntimeError(ROUTER.engine_load_errors)

def play(job):
    seed,variant=job; ROUTER.cache={}
    deck=[r for r,c in FULL_DECK_COUNTS.items() for _ in range(c)]
    import random
    random.Random(seed).shuffle(deck)
    hands=[deck[i:i+17] for i in (0,17,34)]; bottom=deck[51:]; landlord=0; seats=('me','right','left')
    states=[GameState() for _ in range(3)]
    for i,st in enumerate(states): st.initialize_round(hands[i]+bottom if i==landlord else hands[i],seats[(landlord-i)%3],bottom)
    bombs=wj=turns=0; action_counts=Counter(); fail_reason=''
    for turn in range(162):
        actor=(landlord+turn)%3; st=states[actor]; legal=CardRules.generate_legal_moves(st.my_hand_env,st.get_rival_move_env()); dec=ROUTER.decide_play(st); move=dec.cards_env
        if not CardRules.is_legal_move(move,legal): raise RuntimeError((seed,turn,st.my_role,move))
        mt=st.my_role
        info=__import__('game.card_rules',fromlist=['get_move_type']).get_move_type(move)
        action_counts[f'{mt}:{info["type"]}']+=1
        if info['type'] in (4,5):
            bombs+=1; wj += int(info['type']==5)
        if len(move)==len(st.my_hand_env):
            return seed,int(actor!=landlord),turn+1,bombs,wj,dict(action_counts)
        for i,ob in enumerate(states): ob.record_play(seats[(actor-i)%3],env_to_ranks(move),source='legacy_wp_pair')
    raise RuntimeError('limit')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--deals',type=int,default=600); p.add_argument('--seed',type=int,default=1140000); p.add_argument('--workers',type=int,default=3); p.add_argument('--out',default='logs/legacy_wp_paired_large.csv'); a=p.parse_args()
    by={}; started=time.time()
    for variant in ('legacy','wp'):
        with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(variant,)) as pool:
            for seed,w,t,b,bj,ac in pool.map(play,[(s,variant) for s in range(a.seed,a.seed+a.deals)],chunksize=2): by.setdefault(seed,{})[variant]=(w,t,b,bj,ac)
        print(variant,'done',flush=True)
    with open(a.out,'w',newline='',encoding='utf8') as f:
        out=csv.writer(f); out.writerow(['seed','legacy','wp','legacy_turns','wp_turns','legacy_bombs','wp_bombs','legacy_king_bombs','wp_king_bombs'])
        for s in sorted(by): out.writerow([s,by[s]['legacy'][0],by[s]['wp'][0],by[s]['legacy'][1],by[s]['wp'][1],by[s]['legacy'][2],by[s]['wp'][2],by[s]['legacy'][3],by[s]['wp'][3]])
    pairs=Counter((v['legacy'][0],v['wp'][0]) for v in by.values()); legacy=sum(v['legacy'][0] for v in by.values()); wp=sum(v['wp'][0] for v in by.values())
    print('pair_counts',pairs); print('legacy',legacy,len(by),round(legacy/len(by),4)); print('wp',wp,len(by),round(wp/len(by),4)); print('flips',pairs[(0,1)],pairs[(1,0)]); print('elapsed_sec',round(time.time()-started,1))
if __name__=='__main__': main()
