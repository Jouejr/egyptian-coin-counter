"""Egyptian coins in circulation (sources: Numista / Central Bank of Egypt specs).

Each coin is described by what a camera can see: its diameter and the
colour of its centre and outer ring. Gold = brass-plated, silver = nickel-plated.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Coin:
    name: str
    value: float        # EGP
    diameter: float     # mm
    centre: str         # "gold" | "silver"
    ring: str           # "gold" | "silver"


COINS = [
    Coin("25 pt", 0.25, 21.0, "silver", "silver"),       # 2008-today, nickel-plated steel
    Coin("50 pt", 0.50, 23.0, "gold", "gold"),           # 2007-today, brass-plated steel
    Coin("1 EGP", 1.00, 25.0, "gold", "silver"),         # bimetallic: brass centre, nickel ring
    Coin("50 pt (2005)", 0.50, 25.0, "gold", "gold"),    # old large 50 pt: same size as 1 EGP
]

# ISO/IEC 7810 ID-1: bank cards, national ID cards, student cards
CARD_MM = (85.60, 53.98)
