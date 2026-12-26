"""Single classic game diagnostic. Never continue, buy, double or restart."""
from pathlib import Path
import time, sys
from collections import Counter
from dataclasses import dataclass
import cv2
from main import DouZeroMobileBot
from utils.config_loader import load_config
from game.card_rules import ranks_to_env, is_valid_card_multiset
from strategy.bid_double import BID_BUTTONS, opening_bid
from strategy.control import RemainingCards
from game.turn_tracker import reconcile_table, record_opponent_turns

def ranks(cards):
    return [c.rank for c in cards]


def turn_matches_ledger(state, hand, left, right, keys):
    """Reject occlusion before updating history or attempting a fallback play.

    A pass/no_afford button means a rival play must be visible somewhere.
    A free lead (play only) may still show stale opponent areas from the
    previous trick, so visible cards there do not contradict the ledger;
    record_opponent_turns decides play vs pass from turn order, counts
    and the trick, never from an empty area alone.
    """
    if Counter(ranks_to_env(hand)) != Counter(state.my_hand_env):
        return False
    if {'pass', 'no_afford'} & keys and not (left or right):
        return False
    return True


def record_pass(bot, tapped):
    if tapped and bot._round_initialized:
        return bot.state.record_play("me", [])
    return bool(tapped)


def record_new_opponent_plays(state, left, right, status, last_seen,
                              counts=(None, None), actions=None):
    """Record opponent actions (plays and passes) in turn order at my turn.

    Order is right then left (me -> right -> left -> me). Passes are
    inferred from turn state + remaining counts + stale-area signatures,
    so last_move_dict is overwritten with [] and partner_last_card can
    trigger. ``actions`` carries tracker-reconciled actions when the
    reconcile status is verified/repaired; ``left``/``right`` remain the
    visible areas for dedup signatures.
    """
    return record_opponent_turns(
        state, left, right, counts, last_seen,
        my_turn=True, status=status, actions=actions)


MAX_DECISION_RETRIES = 3


class DecisionRetry:
    """Bounded release of prior_action after a failed decision attempt.

    Without this, one failed tap/selection leaves prior_action set to the
    current hand and the same turn is never retried (the game times out
    into托管). note_failure returns True while another attempt is allowed.
    """

    def __init__(self, max_retries=MAX_DECISION_RETRIES):
        self.max_retries = max_retries
        self.failures = 0
        self.hand = None

    def note_failure(self, hand):
        if tuple(hand) != self.hand:
            self.hand = tuple(hand)
            self.failures = 0
        self.failures += 1
        return self.failures <= self.max_retries

    def reset(self):
        self.failures = 0
        self.hand = None


def fallback_lead(hand):
    """Smallest card to lead when no decision is available, or None.

    The hand area is sorted left-to-right in descending rank order
    (opening_bid enforces the same invariant), so the last card is the
    smallest only after that ordering is validated. A shuffled or
    misread hand returns None instead of leading a big card by mistake.
    """
    if not hand or not is_valid_card_multiset(hand):
        return None
    env = [ranks_to_env([r])[0] for r in hand]
    if env != sorted(env, reverse=True):
        return None
    return [hand[-1]]


def check_remaining(state, first_counts, det):
    """A consistent screen/ledger conflict makes hidden-card inference unsafe."""
    for seat, previous in zip(("left", "right"), first_counts):
        observed = getattr(det, seat + "_count")
        if previous is not None and previous == observed and observed != state.num_cards_left[seat]:
            state.mark_desync(f"{seat} expected {state.num_cards_left[seat]}, screen {observed}")
            return False
    return True


def shifted_states(before, after, hand):
    """Per-card raised state. None means an animation or occlusion hid the glyph."""
    if before.shape != after.shape or before.shape[:2] != (1080, 2400) or not hand:
        return None
    states = []
    for card in hand:
        x = round(card.cx)
        if not (288 <= x <= 2250 and 750 <= card.cy <= 768):
            states.append(None)
            continue
        glyph = before[688:784, x-24:x+24]
        if glyph.std() < 20:
            states.append(None)
            continue
        area = after[638:798, x-30:x+30]
        _, score, _, (dx, dy) = cv2.minMaxLoc(
            cv2.matchTemplate(area, glyph, cv2.TM_CCOEFF_NORMED))
        shift = 50 - dy
        if score < 0.89 or abs(dx-6) > 4:
            states.append(None)
            continue
        if 24 <= shift <= 34:
            states.append(True)
        elif abs(shift) > 3:
            states.append(None)
        else:
            states.append(False)
    return states


def shifted_indices(before, after, hand):
    """Return indices of cards visibly raised from the original hand positions."""
    states = shifted_states(before, after, hand)
    if states is None or any(s is None for s in states):
        return None
    return [i for i, moved in enumerate(states) if moved]


def shifted_ranks(before, after, hand):
    indices = shifted_indices(before, after, hand)
    return None if indices is None else [hand[i].rank for i in indices]


def next_touch(hand, target, raised):
    """Return (index, deselect) using the latest verified raised cards."""
    wanted = Counter(target)
    have = Counter(hand[i].rank for i in raised)
    for i in raised:
        if have[hand[i].rank] > wanted[hand[i].rank]:
            return i, True
    # Select the main group before wings to avoid auto-completing e.g. 334455.
    pending = [i for i, card in enumerate(hand)
               if i not in raised and have[card.rank] < wanted[card.rank]]
    if not pending:
        return None
    return max(pending, key=lambda i: (wanted[hand[i].rank], hand[i].cx)), False


def selection_progress_indices(before, after, original, checked, target):
    """Track target cards during a multi-tap sequence despite one rank OCR error."""
    if "play" not in checked.buttons or checked.trustee:
        return None
    if set(checked.buttons) & {"continue", "close_x", "start", "unhost"}:
        return None
    hand = original.my_hand
    before_ranks, after_ranks = ranks(hand), ranks(checked.my_hand)
    mismatch = sum((Counter(before_ranks) - Counter(after_ranks)).values())
    mismatch += sum((Counter(after_ranks) - Counter(before_ranks)).values())
    if mismatch > 1:
        return None
    wanted = Counter(target)
    if any(Counter(before_ranks)[rank] < count for rank, count in wanted.items()):
        return None
    states = shifted_states(before, after, hand)
    if states is None:
        return None
    target_indices = [i for i, card in enumerate(hand) if card.rank in wanted]
    if any(states[i] is None for i in target_indices):
        return None
    moved_target = Counter(hand[i].rank for i in target_indices if states[i])
    if moved_target - wanted:
        return None
    if any(states[i] is True for i, card in enumerate(hand) if card.rank not in wanted):
        return None
    if sum(states[i] is None for i, card in enumerate(hand) if card.rank not in wanted) > 1:
        return None
    return [i for i in target_indices if states[i]]


def verified_selection(before, after, original, checked, target):
    indices = selection_progress_indices(before, after, original, checked, target)
    if indices is None:
        return None
    moved = [original.my_hand[i].rank for i in indices]
    return moved if Counter(moved) == Counter(target) and moved else None


@dataclass
class PendingPlay:
    before: object
    original: object
    cards: list
    sent: float
    repeats: int = 0
    stable: int = 0

    def observe(self, image, det, now):
        """A button tap is not proof of a play. Never resubmit on a new table."""
        hand = ranks(det.my_hand)
        old = ranks(self.original.my_hand)
        if Counter(hand) == Counter(old) - Counter(self.cards):
            return "confirmed"
        prompt = {"play", "pass", "hint", "no_afford"}
        keys = set(det.buttons)
        if (hand != old or det.trustee or "play" not in keys
                or keys & {"unhost","continue","play_again","start","popup_close","close_x"}
                or keys & prompt != set(self.original.buttons) & prompt
                or ranks(det.left_played) != ranks(self.original.left_played)
                or ranks(det.right_played) != ranks(self.original.right_played)):
            self.stable = 0
            return "wait"
        self.stable += 1
        if self.stable < 2 or now - self.sent < 1.1:
            return "wait"
        raised = shifted_ranks(self.before, image, self.original.my_hand)
        if raised is None:
            return "wait"
        if Counter(raised) == Counter(self.cards) and not self.repeats:
            return "retry"
        if "pass" in keys and (not raised or self.repeats):
            return "pass"
        return "wait"


def run(from_result=False, resume_live=False):
    out = Path("logs") / ("single_" + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir()
    print(out,flush=True)
    t0=time.monotonic()
    def log(*args):
        line=f"{time.monotonic()-t0:6.1f} "+" ".join(map(str,args))
        print(line,flush=True)
        with (out/"report.txt").open("a",encoding="utf-8") as f: print(line,file=f)
    b=DouZeroMobileBot(load_config("config"))
    c=b.client
    c.connect()
    cap=b.capture
    if not c.is_game_foreground(): raise RuntimeError("Game not foreground")
    log(cap.start())
    def frame():
        if (out/'stop').exists() or not c.is_game_foreground(): raise RuntimeError("Stopped")
        im,age=cap.latest()
        if im is None or im.shape[:2]!=(1080,2400) or age>500: raise RuntimeError("No current landscape frame")
        return im
    def save(name,im):
        cv2.imwrite(str(out/(name+".jpg")),im,[cv2.IMWRITE_JPEG_QUALITY,94])
    entry_sent=False
    def tap(d,k):
        nonlocal entry_sent
        if k in ('start','continue') and entry_sent:raise RuntimeError('One entry only')
        if k not in BID_BUTTONS and k not in ('start','continue','quick_start','no_double','play','pass','hint','no_afford'): raise ValueError(k)
        if k not in d.buttons or d.buttons[k].confidence<0.80:return False
        im=frame()
        btn=d.buttons[k]
        x,y,u,v=btn.bbox
        score=cv2.matchTemplate(im[y:v,x:u],source[0][y:v,x:u],cv2.TM_CCOEFF_NORMED)[0,0]
        if score<.76: log('button changed',k,score);return False
        if k in ('start','continue','quick_start'):entry_sent=True
        log('tap',k,int(btn.cx),int(btn.cy))
        c.driver.click(int(btn.cx),int(btn.cy))
        time.sleep(.34)
        return True
    def detect():
        im=frame()
        source[0]=im
        d=b.detector.detect(im)
        if d.mode_is_classic is False:raise RuntimeError('Not classic')
        return im,d
    source=[None]
    def selected(d):
        return b.executor.detect_selected_cards(
            d.my_hand, d.frame_size[1], b.executor.card_selected_offset_y,
            b.executor.selected_offset_factor)
    try:
        im,d=detect()
        if resume_live:
            ref=None
            boxes=[]
            button=None
            if not d.my_hand and not (set(d.buttons) & (BID_BUTTONS | {'double','no_double','play','pass'})):
                raise RuntimeError("No active game detected")
        elif from_result:
            ref=cv2.imread('logs/pre_kpair_retest.png')
            boxes=[(890,985,1784,2096),(150,242,1930,2300)]
            button='continue'
            if set(d.buttons)!={'continue'}: raise RuntimeError("Not on verified result")
            if abs(d.buttons['continue'].cx - 1846) <= 5:
                # Victory screen with a share icon shifts Continue to the left.
                ref=cv2.imread('logs/single_20261220_222910/result.jpg')
                boxes=[(890,985,1690,2002),(120,310,1150,1490)]
        elif sys.argv[1:]==["--from-menu"]:
            ref=cv2.imread('logs/current_phone.png')
            boxes=[(0,1080,0,2400)]
            button='quick_start'
            if not (set(d.buttons)=={'quick_start'} and not d.my_hand):raise RuntimeError("Not on verified classic menu")
        else:
            ref=cv2.imread('logs/before_match.png')
            boxes=[(505,690,1210,1620),(815,950,2100,2395)]
            button='start'
            if not (d.mode_is_classic and set(d.buttons)=={'start'} and not d.my_hand):return
        if not resume_live and (ref is None or ref.shape!=im.shape): raise RuntimeError("Missing verified reference")
        for a,z,l,r in boxes:
            score=cv2.matchTemplate(im[a:z,l:r],ref[a:z,l:r],cv2.TM_CCOEFF_NORMED)[0,0]
            log("entry comparison",score)
            if score<.90:raise RuntimeError('Check entry')
        save("lobby",im)
        if button is not None and not tap(d,button):return
        begun=time.monotonic()
        last=None
        active=resume_live
        prevhand=[]
        prior_action=''
        turn=0
        pending=None
        empty=0
        acted=set()
        last_bottom=[]
        last_bid=None
        seen_play=False
        previous_tracker=None
        last_observed_opponent_plays={}
        decision_retry=DecisionRetry()
        lastshot=0
        def fail_decision(reason):
            # Release prior_action so this turn is retried, up to the cap;
            # after that keep it set and wait for the turn to move on.
            nonlocal prior_action
            if decision_retry.note_failure(hand):
                log("decision failed, releasing prior_action for retry",
                    decision_retry.failures, reason)
                prior_action=''
            else:
                log("decision failed, retry cap reached", reason)
                prior_action=tuple(hand)
        for i in range(420):
            if time.monotonic()-begun>300:break
            im,d=detect()
            hand=ranks(d.my_hand)
            left,right=ranks(d.left_played),ranks(d.right_played)
            keys=set(d.buttons)
            phase=b.sm.infer_phase(d).value
            sig=(phase,','.join(sorted(keys)),d.landlord_seat,','.join(hand),','.join(left),','.join(right))
            if sig!=last or time.monotonic()-lastshot>3:
                log(i,*sig)
                save(f"f{i:03}",im)
                lastshot=time.monotonic()
                last=sig
            if from_result and not active and 'continue' in keys and time.monotonic()-begun<4:
                continue
            if 'continue' in keys or 'play_again' in keys or (active and 'start' in keys):
                log("end screen, no continuation")
                time.sleep(.7)
                save('end',frame())
                break
            if not active and time.monotonic()-begun>22:
                log('No deal detected');break
            if hand:active=True
            empty=empty+1 if active and not hand else 0
            if empty>=9:
                log("table cleared");save('end',im);break
            if d.trustee or 'unhost' in keys:
                log('automatic host detected; stop controlling this game')
                save('host_detected',im)
                break
            if not hand or keys & {'close_x','popup_close','start','quick_start','ddz_entry'}:
                continue
            if len(hand)>20 or not is_valid_card_multiset(hand):continue
            if b._round_initialized and d.landlord_seat == "unknown":
                d.landlord_seat = b.state.landlord_seat
            if pending:
                outcome=pending.observe(im,d,time.monotonic())
                if outcome=="confirmed":
                    old,cards=ranks(pending.original.my_hand),pending.cards
                    save(f"confirmed{turn:02}",im)
                    log('confirmed hand change',cards,len(old),'->',len(hand))
                    if b._round_initialized:b.state.record_play("me",cards,source="self_exec")
                    pending=None
                    prior_action=''
                    decision_retry.reset()
                else:
                    if outcome=="retry":
                        if verified_selection(pending.before,im,pending.original,d,pending.cards):
                            log("retry unconfirmed selection",turn)
                            pending.repeats+=1
                            pending.stable=0
                            pending.sent=time.monotonic()
                            tap(d,"play")
                    elif outcome=="pass" and tap(d,"pass"):
                        log("unaccepted play, passed",turn)
                        record_pass(b,True)
                        pending=None
                        decision_retry.reset()
                    continue
            stable=hand==prevhand
            prevhand=hand
            if not stable: continue
            if not seen_play and keys & BID_BUTTONS:
                if phase != 'BIDDING':
                    continue
                bid=b.bid_round.propose(b.bid_eval,hand,d.buttons)
                if bid is not None:
                    log('bid',bid.action,bid.source,round(bid.score,4))
                    if tap(d,bid.action):
                        b.bid_round.commit(hand,bid.action)
                        last_bid=bid.action
                        if b.ledger.current_game:
                            b.ledger.current_game.bid_action=bid.action
                continue
            if not b._round_initialized and ((d.landlord_seat=='me' and len(hand)==20) or (d.landlord_seat in ('left','right') and len(hand)==17)):
                b._last_frame=im
                if b._ensure_round_initialized(d):
                    log("role",b.state.my_role)
                    if b.ledger.current_game and last_bid:
                        b.ledger.current_game.bid_action=last_bid
            if (b._round_initialized and not seen_play and not b.state.bottom_cards_locked
                    and not left and not right and hasattr(b.detector, 'read_open_bottom')):
                bottom=b.detector.read_open_bottom(im)
                if bottom and bottom == last_bottom and b.state.lock_bottom_cards_if_needed(bottom):
                    log("confirmed bottom",bottom)
                last_bottom=bottom
            if 'no_double' in keys and not seen_play and 'no_double' not in acted:
                if tap(d,'no_double'):acted.add('no_double')
                continue
            if not keys.intersection({'play','pass','hint','no_afford'}):
                prior_action=''
                decision_retry.reset()
                continue
            if not ('play' in keys or 'pass' in keys or 'no_afford' in keys):continue
            # Recheck the turn before accepting a new table history. Animated cards,
            # clock digits or an unfinished landlord badge can corrupt all later turns.
            first_counts=(None,None)
            first_jokers=d.joker_counts
            tracker=None
            if prior_action != tuple(hand):
                before=(hand,left,right)
                first_counts=(d.left_count,d.right_count)
                read_tracker=getattr(b.detector, "read_classic_tracker", None)
                first_tracker=read_tracker(im) if read_tracker else None
                first_keys=keys & {'pass','play','no_afford'}
                im,d=detect()
                hand,left,right=map(ranks,(d.my_hand,d.left_played,d.right_played))
                keys=set(d.buttons)
                if (hand,left,right)!=before or keys & {'play','pass','no_afford'} != first_keys:
                    log('unstable table; waiting for next frame')
                    continue
                if first_tracker and first_tracker == read_tracker(im):
                    tracker=first_tracker
                if d.trustee or keys & {'unhost','continue','start','close_x','popup_close'}:
                    continue
                if not b._round_initialized and d.landlord_seat!='unknown':
                    b._last_frame=im
                    if b._ensure_round_initialized(d):log('role after recheck',b.state.my_role)
            if prior_action==tuple(hand):continue
            if selected(d) or any(v.cy < 750 for v in d.my_hand):
                # A raised selection left by a failed attempt blocks the
                # retry; count it against the same cap instead of spinning.
                if decision_retry.failures:
                    fail_decision("selection still raised")
                continue
            if b._round_initialized and (pending is not None or not turn_matches_ledger(
                    b.state, hand, left, right, keys)):
                log("hand or table inconsistent; waiting for next frame")
                continue
            seen_play=True
            turn+=1
            prior_action=tuple(hand)
            save(f'before{turn:02}',im)
            target=None
            if b._round_initialized and pending is None and Counter(ranks_to_env(hand))==Counter(b.state.my_hand_env):
                counts=(d.left_count,d.right_count)
                stable_counts=counts if counts==first_counts else (None,None)
                visible_left,visible_right=left,right
                act_left,act_right,status=reconcile_table(
                    b.state,left,right,stable_counts,tracker,previous_tracker)
                log("tracker", status, "left", act_left, "right", act_right,
                    "visible", visible_left, visible_right)
                previous_tracker=tracker if status in ("verified","repaired") else None
                if status=="conflict":
                    b.state.mark_desync("记牌器与牌面或两家余牌不一致")
                actions=({"left":act_left,"right":act_right}
                         if status in ("verified","repaired") else None)
                recorded=record_new_opponent_plays(
                    b.state, visible_left, visible_right, status,
                    last_observed_opponent_plays,
                    counts=stable_counts, actions=actions)
                log("opponent actions", recorded)
                if not check_remaining(b.state,first_counts,d):
                    log("remaining count mismatch",b.state.desync_reason)
                b.state.joker_counts = d.joker_counts if first_jokers == d.joker_counts else None
                cards_left = RemainingCards(b.state)
                log("jokers BJ,SJ", b.state.joker_counts, "conflict", cards_left.joker_conflict,
                    "rocket possible", {s: cards_left.rocket_possible(s) for s in ("left","right")})
                rival=b.state.get_rival_move_env()
                if bool(rival)==('pass' in keys or 'no_afford' in keys):
                    try:
                        decision,_=b._decide_play(d.countdown_s)
                    except Exception as exc:
                        log("decision raised, using fallback",turn,repr(exc))
                        decision=None
                    if decision is not None:
                        target=decision.cards_ranks
                        log('decision',turn,decision.source,target,decision.state_synced,
                            'left',b.state.num_cards_left['left'],'right',b.state.num_cards_left['right'],
                            decision.note)
            if 'no_afford' in keys:
                if record_pass(b, tap(d,'no_afford')):
                    decision_retry.reset()
                else:
                    fail_decision("no_afford tap failed")
                continue
            if target is None and 'pass' in keys:
                log("fallback pass",turn,"role",b.state.my_role,"synced",b.state.state_synced)
            if target==[] or (target is None and 'pass' in keys):
                if record_pass(b, tap(d,'pass')):
                    decision_retry.reset()
                else:
                    fail_decision("pass tap failed")
                continue
            if 'play' not in keys:
                fail_decision("no play button")
                continue
            if not target:
                if 'hint' in keys:
                    if not tap(d,'hint'):
                        fail_decision("hint tap failed")
                        continue
                    log("fallback hint")
                    time.sleep(.3)
                    hint_im,hint_det=detect()
                    target=shifted_ranks(im,hint_im,d.my_hand)
                    if not target:
                        fail_decision("hint selection unreadable")
                        continue
                    log("hint target",target)
                else:
                    target=fallback_lead(hand)
                    log("fallback lead",target)
                    if not target:
                        fail_decision("hand order invalid for fallback lead")
                        continue
            if target:
                picked=b.executor.match_target_instances(d.my_hand,target)
                if not picked:
                    fail_decision("target cards not in hand")
                    continue
                hand_instances=d.my_hand
                corrections=0
                # Check the live play button and all glyph shifts between taps.
                # Run the full detector again before submitting the selection.
                x1,y1,x2,y2=d.buttons['play'].bbox
                play_ref=im[y1:y2,x1:x2]
                for _ in range(len(target)+4):
                    current=frame()
                    if cv2.matchTemplate(current[y1:y2,x1:x2],play_ref,cv2.TM_CCOEFF_NORMED)[0,0]<.76:break
                    raised=shifted_indices(im,current,hand_instances)
                    if raised is None:
                        time.sleep(.12)
                        continue
                    touch=next_touch(hand_instances,target,raised)
                    if touch is None:break
                    index,undo=touch
                    if undo:
                        if corrections>=2:break
                        time.sleep(.12)
                        fresh=frame()
                        if cv2.matchTemplate(fresh[y1:y2,x1:x2],play_ref,cv2.TM_CCOEFF_NORMED)[0,0]<.76:break
                        if shifted_indices(im,fresh,hand_instances)!=raised:continue
                        corrections+=1
                        log('correct extra selection',turn,hand_instances[index].rank)
                    card=hand_instances[index]
                    if not (288<=card.cx<=2250 and 680<=card.cy<=825):raise RuntimeError("Unexpected card position")
                    c.driver.click(int(card.cx),int(card.cy)-(29 if undo else 0))
                    time.sleep(.28)
            got = None
            for attempt in range(2):
                after,check=detect()
                save(f"selected{turn:02}_{attempt}",after)
                got = verified_selection(im, after, d, check, target)
                log('selection',turn,got,'target',target)
                if got or "play" not in check.buttons:
                    break
                time.sleep(.15)
            if not got:
                log('selection not verified')
                if 'pass' in check.buttons and record_pass(b, tap(check,'pass')):
                    decision_retry.reset()
                else:
                    fail_decision("selection not verified")
                continue
            if tap(check,'play'):
                pending=PendingPlay(im,d,got,time.monotonic())
                decision_retry.reset()
                log('submitted',turn,got)
                time.sleep(.25)
            else:
                fail_decision("play tap failed")
    finally:
        cap.stop()
        log('stopped')

if __name__=="__main__":
    if sys.argv[1:]==["--one-game"]:
        run()
    elif sys.argv[1:]==["--from-verified-result"]:
        run(from_result=True)
    elif sys.argv[1:]==["--from-menu"]:
        run()
    elif sys.argv[1:]==["--resume-live"]:
        run(resume_live=True)
