from __future__ import annotations
import argparse,csv,random,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from game.card_rules import CardRules,FULL_DECK_COUNTS,env_to_ranks
from game.state import GameState
from scripts.compare_classic import OfflineRouter
from strategy.control import bomb
from utils.config_loader import load_config

ROUTER=None
VARIANTS=('current','wp','adp','170048000')

def paths(variant):
    farmers='models/douzero_official/douzero_WP'
    if variant=='current':
        landlord='models/douzero/resnet_landlord.ckpt'
    else:
        folder = {'wp': 'douzero_WP', 'adp': 'douzero_ADP', '170048000': '170048000'}[variant]
        landlord=f'models/douzero_official/{folder}/landlord.ckpt'
    return {'landlord':landlord,
            'landlord_up':f'{farmers}/landlord_up.ckpt',
            'landlord_down':f'{farmers}/landlord_down.ckpt'}

def setup(variant, configured_rules=False):
    global ROUTER
    cfg=load_config('config').strategy
    cfg['endgame']['enabled']=False
    cfg['timing']['turn_hard_limit_s']=60.0
    cfg['engine']['douzero']['model_paths']=paths(variant)
    if not configured_rules:
        cfg.update(teammate_protection=True, down_partner_review=False, up_partner_review=False,
                   partner_last_card=False, landlord_block_last=False, pressure_review=False,
                   cover_finish=False)
    ROUTER=OfflineRouter(cfg)
    ROUTER.engine_timeout_s=30.0; ROUTER.cache={}
    if not all(ROUTER.engine.is_ready(r) for r in ('landlord','landlord_up','landlord_down')):
        raise RuntimeError(ROUTER.engine_load_errors)

def play(job):
    seed,variant=job; ROUTER.cache={}
    deck=[r for r,c in FULL_DECK_COUNTS.items() for _ in range(c)]
    random.Random(seed).shuffle(deck)
    hands=[deck[i:i+17] for i in (0,17,34)]; bottom=deck[51:]; landlord=0
    seats=('me','right','left'); states=[GameState() for _ in range(3)]
    for i,st in enumerate(states):
        st.initialize_round(hands[i]+bottom if i==landlord else hands[i],seats[(landlord-i)%3],bottom)
    quads=rockets=0
    for turn in range(162):
        actor=(landlord+turn)%3; st=states[actor]
        legal=CardRules.generate_legal_moves(st.my_hand_env,st.get_rival_move_env())
        dec=ROUTER.decide_play(st); move=dec.cards_env
        if not CardRules.is_legal_move(move,legal): raise RuntimeError((seed,variant,turn,st.my_role,move))
        if dec.source == "rule_fallback":
            raise RuntimeError((seed, variant, turn, dec.note))
        if bomb(move):
            if len(move) == 2:
                rockets += 1
            else:
                quads += 1
        if len(move)==len(st.my_hand_env):
            return seed, int(actor==landlord), int(actor!=landlord), turn+1, quads+rockets, quads, rockets
        for i,ob in enumerate(states): ob.record_play(seats[(actor-i)%3],env_to_ranks(move),source='landlord_model_compare')
    raise RuntimeError('turn limit')

def main():
    p=argparse.ArgumentParser();p.add_argument('--deals',type=int,default=500);p.add_argument('--seed',type=int,default=1250000);p.add_argument('--workers',type=int,default=3);p.add_argument('--out',default='logs/landlord_variants_125.csv');p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS));a=p.parse_args()
    allrows=[]; start=time.time()
    for variant in a.variants:
        with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(variant,)) as pool:
            rows=list(pool.map(play,[(s,variant) for s in range(a.seed,a.seed+a.deals)],chunksize=2))
        allrows.extend((variant,*r) for r in rows)
        lw=sum(r[1] for r in rows); fw=sum(r[2] for r in rows)
        print(variant,'landlord',lw,a.deals,round(lw/a.deals,4),'farmers',fw,a.deals,round(fw/a.deals,4),flush=True)
    with open(a.out,'w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['variant','seed','landlord_win','farmer_win','turns','bombs','quads','rockets']);w.writerows(allrows)
    print('elapsed',round(time.time()-start,1))
if __name__=='__main__':main()
