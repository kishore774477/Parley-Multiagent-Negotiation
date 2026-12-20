"""The alternating-offers protocol (Rubinstein 1982, in its multi-issue
"stacked" form used by the ANAC competitions), enforced as a state machine.

Rules the protocol checks on every message, whoever the agent is:
- turns alternate, starting with the first party;
- `accept` is only legal when an offer is on the table;
- every offered bid must be a real outcome of the domain;
- nothing may be said after the negotiation has ended.

Three ways a negotiation ends, and the protocol guarantees one of them
happens, so it can never loop forever:
1. `agreement`  : one side accepts the offer on the table.
2. `deadlock`   : one side declares it (its own detector) and leaves.
3. `stalemate`  : the protocol's own guard. Neither side has made a new bid
   for `stall_turns` turns in a row, so further rounds cannot change anything.
4. `deadline`   : `max_rounds` rounds used up (the hard backstop).
"""
from dataclasses import dataclass, field


class ProtocolError(Exception):
    pass


@dataclass
class Session:
    scenario: object
    parties: tuple                    # (first, second) agents
    max_rounds: int = 60
    stall_turns: int = 80
    transcript: list = field(default_factory=list)
    on_table: tuple = None
    turn: int = 0
    ended: bool = False
    result: dict = None
    _seen: set = field(default_factory=set)
    _since_new: int = 0

    @property
    def max_turns(self) -> int:
        return 2 * self.max_rounds

    def _role(self, idx):
        return ("buyer", "seller")[idx]

    def _log(self, who, kind, bid=None, reason=""):
        sc = self.scenario
        entry = {"turn": self.turn, "round": self.turn // 2 + 1, "from": self._role(who), "action": kind}
        if bid is not None:
            entry["bid"] = list(bid)
            entry["terms"] = sc.describe(bid)
            entry["u_buyer"] = round(sc.buyer.utility(bid), 4)
            entry["u_seller"] = round(sc.seller.utility(bid), 4)
        if reason:
            entry["reason"] = reason
        self.transcript.append(entry)

    def _finish(self, outcome, by=None, reason="", bid=None):
        self.ended = True
        sc = self.scenario
        self.result = {"outcome": outcome, "turns": self.turn + 1, "rounds": self.turn // 2 + 1,
                       "by": self._role(by) if by is not None else None, "reason": reason}
        if bid is not None:
            self.result.update({"bid": list(bid), "terms": sc.describe(bid),
                                "u_buyer": round(sc.buyer.utility(bid), 4),
                                "u_seller": round(sc.seller.utility(bid), 4)})

    def submit(self, who: int, action):
        """Apply one message from party `who` (0 or 1). Raises ProtocolError on
        any illegal move."""
        if self.ended:
            raise ProtocolError("negotiation has already ended")
        if who != self.turn % 2:
            raise ProtocolError(f"out of turn: it is the {self._role(self.turn % 2)}'s turn")
        if action.kind == "accept":
            if self.on_table is None:
                raise ProtocolError("nothing to accept: no offer on the table")
            self._log(who, "accept", self.on_table)
            self._finish("agreement", who, bid=self.on_table)
            return
        if action.kind == "end":
            self._log(who, "end", reason=action.reason)
            self._finish("deadlock", who, reason=action.reason)
            return
        if action.kind != "offer":
            raise ProtocolError(f"unknown action {action.kind!r}")
        bid = tuple(int(x) for x in action.bid) if action.bid is not None else None
        if bid is None or len(bid) != len(self.scenario.issues) or not all(
                0 <= o < len(i.options) for o, i in zip(bid, self.scenario.issues)):
            raise ProtocolError(f"bid {action.bid!r} is not an outcome of this domain")
        self._log(who, "offer", bid)
        key = (who, bid)
        self._since_new = 0 if key not in self._seen else self._since_new + 1
        self._seen.add(key)
        self.on_table = bid
        if self._since_new >= self.stall_turns:
            self._finish("stalemate", reason=f"no new bid from either side for {self.stall_turns} turns")
            return
        if self.turn + 1 >= self.max_turns:
            self._finish("deadline", reason=f"{self.max_rounds} rounds used up")
            return
        self.turn += 1

    def run(self) -> dict:
        for agent in self.parties:          # the deadline is public
            if hasattr(agent, "max_rounds"):
                agent.max_rounds = self.max_rounds
        while not self.ended:
            who = self.turn % 2
            t = self.turn / max(1, self.max_turns - 1)
            self.submit(who, self.parties[who].respond(self.on_table, t))
        return self.result


def negotiate(scenario, buyer_agent, seller_agent, max_rounds: int = 60, stall_turns: int = 80) -> dict:
    s = Session(scenario, (buyer_agent, seller_agent), max_rounds=max_rounds, stall_turns=stall_turns)
    result = s.run()
    return {"result": result, "transcript": s.transcript}
