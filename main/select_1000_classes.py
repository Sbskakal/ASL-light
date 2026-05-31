"""
Select ~1000 sentence-formable classes from the full 2,731-class English ASL dataset.

Strategy:
  1. Read the full class list from tests/eng_model1/class_names.json
  2. Match each class against a curated set of "base words" that are useful for
     forming sentences (pronouns, common verbs, question words, everyday nouns,
     adjectives, prepositions, numbers, time words, greetings, etc.)
  3. Collect all matching classes (including variants like WANT1/WANT2)
  4. Save the filtered list + metadata for training and live inference

Output:
  experiments/exp_1000_classes/english_1000/class_names.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from collections import defaultdict

# ── Paths ──────────────────────────────────────────────────────────────
FULL_CLASSES_PATH = Path("tests/eng_model1/class_names.json")
OUTPUT_DIR = Path("experiments/exp_1000_classes/english_1000")
OUTPUT_PATH = OUTPUT_DIR / "class_names.json"

# ── Curated base words that can form sentences ─────────────────────────
# These are the "canonical" forms. The matcher will find all variants
# (e.g., "WANT" matches WANT1, WANT2, DONTWANT, etc.)

SENTENCE_WORDS: dict[str, list[str]] = {
    # ── Pronouns / People ──────────────────────────────────────────
    "pronouns": [
        "I", "ME", "MY", "MINE", "MYSELF", "YOU", "YOUR", "YOURSELF",
        "HE", "HIS", "SHE", "HER", "WE", "US", "OUR", "THEY", "THEM",
        "IT", "SELF", "EVERYBODY", "EVERYONE", "ANYONE", "SOMEONE",
        "PERSON", "PEOPLE", "MAN", "WOMAN", "BOY", "GIRL", "CHILD",
        "CHILDREN", "BABY", "FRIEND", "FAMILY", "PARENTS", "MOTHER",
        "FATHER", "BROTHER", "SISTER", "SON", "DAUGHTER", "HUSBAND",
        "WIFE", "AUNT", "UNCLE", "COUSIN", "NEPHEW", "NIECE",
        "GRANDMOTHER", "GRANDFATHER", "BOSS", "TEACHER", "STUDENT",
        "DOCTOR", "NURSE", "POLICEMAN", "NEIGHBOR", "ROOMMATE",
        "BOYFRIEND", "GIRLFRIEND",
    ],
    # ── Question words ──────────────────────────────────────────────
    "questions": [
        "WHAT", "WHEN", "WHERE", "WHO", "WHY", "HOW", "WHICH",
    ],
    # ── Common verbs ────────────────────────────────────────────────
    "verbs": [
        "BE", "HAVE", "DO", "GO", "COME", "WANT", "NEED", "LIKE",
        "LOVE", "HATE", "KNOW", "THINK", "FEEL", "SEE", "LOOK",
        "HEAR", "LISTEN", "SAY", "TELL", "TALK", "SPEAK", "ASK",
        "ANSWER", "GIVE", "TAKE", "GET", "MAKE", "PUT", "KEEP",
        "LET", "FIND", "LOSE", "BUY", "SELL", "PAY", "SPEND",
        "EAT", "DRINK", "COOK", "SLEEP", "WAKE", "LIVE", "DIE",
        "WORK", "PLAY", "STUDY", "LEARN", "TEACH", "READ", "WRITE",
        "SIT", "STAND", "WALK", "RUN", "DRIVE", "FLY", "SWIM",
        "OPEN", "CLOSE", "START", "STOP", "FINISH", "BEGIN", "END",
        "HELP", "TRY", "USE", "CALL", "SEND", "SHOW", "MOVE",
        "BRING", "CARRY", "HOLD", "PUSH", "PULL", "TURN", "CHANGE",
        "WAIT", "HOPE", "WISH", "BELIEVE", "UNDERSTAND", "REMEMBER",
        "FORGET", "MEAN", "MATTER", "HAPPEN", "BECOME", "CONTINUE",
        "LEAVE", "ARRIVE", "RETURN", "FOLLOW", "MEET", "WATCH",
        "WEAR", "CLEAN", "WASH", "BREAK", "CUT", "FALL", "GROW",
        "BUILD", "SING", "DANCE", "LAUGH", "CRY", "SMILE", "DREAM",
        "CHOOSE", "DECIDE", "AGREE", "PROMISE", "FORGIVE", "ACCEPT",
        "REFUSE", "ALLOW", "WIN", "LOSE", "FIGHT", "KILL",
        "MARRY", "DIVORCE", "TOUCH", "CATCH", "THROW", "DRAW",
        "PAINT", "FIX", "SAVE", "SHARE", "JOIN", "CREATE",
        "EXPLAIN", "DESCRIBE", "SUGGEST", "COMPLAIN", "WORRY",
        "ENJOY", "HATE", "PREFER", "IMAGINE", "GUESS", "SUPPOSE",
        "REALIZE", "NOTICE", "RECOGNIZE", "INTRODUCE", "OFFER",
        "COST", "ORDER", "PICK", "DROP", "HIDE", "STEAL",
        "LEND", "BORROW", "OWE", "EARN", "COUNT", "MEASURE",
        "MIX", "POUR", "FILL", "EMPTY", "PRESS", "COVER",
        "REMOVE", "ADD", "CHECK", "TEST", "VISIT", "TRAVEL",
        "REST", "RELAX", "EXERCISE", "PRACTICE", "PREPARE",
        "PLAN", "SET", "HIT", "KICK", "JUMP", "CLIMB",
        "RIDE", "ROW", "SAIL", "SKI", "SKATE",
        # Negative forms
        "CAN", "CANNOT", "DONT", "NOT", "NEVER",
    ],
    # ── Common nouns ────────────────────────────────────────────────
    "nouns": [
        "HOME", "HOUSE", "SCHOOL", "WORK", "JOB", "CAR", "FOOD",
        "WATER", "MONEY", "TIME", "DAY", "NIGHT", "WEEK", "MONTH",
        "YEAR", "MORNING", "AFTERNOON", "EVENING", "NAME", "WORD",
        "LANGUAGE", "SIGN", "BOOK", "PHONE", "COMPUTER", "DOOR",
        "WINDOW", "TABLE", "CHAIR", "BED", "ROOM", "KITCHEN",
        "BATHROOM", "STREET", "ROAD", "CITY", "COUNTRY", "WORLD",
        "PLACE", "THING", "STORY", "GAME", "MOVIE", "MUSIC",
        "COLOR", "LIGHT", "FIRE", "AIR", "WATER", "SUN", "MOON",
        "STAR", "SKY", "SEA", "OCEAN", "RIVER", "MOUNTAIN", "TREE",
        "FLOWER", "ANIMAL", "DOG", "CAT", "BIRD", "FISH", "HORSE",
        "HAND", "HEAD", "FACE", "EYE", "EAR", "NOSE", "MOUTH",
        "BODY", "HEART", "MIND", "LIFE", "DEATH", "LOVE", "HATE",
        "WAR", "PEACE", "FRIEND", "FAMILY", "GOD", "CHURCH",
        "PAPER", "LETTER", "PICTURE", "IDEA", "PROBLEM", "QUESTION",
        "NEWS", "INFORMATION", "INTERNET", "TV", "RADIO", "CAMERA",
        "CLOTHES", "SHIRT", "PANTS", "SHOES", "HAT", "DRESS",
        "BAG", "KEY", "WALLET", "CLOCK", "WATCH", "RING",
        "COFFEE", "TEA", "MILK", "BREAD", "EGG", "MEAT",
        "FRUIT", "APPLE", "BANANA", "ORANGE", "CAKE", "CANDY",
        "ICE", "CREAM", "SALT", "SUGAR", "SOUP", "SALAD",
        "RICE", "CHEESE", "CHICKEN", "FISH", "PIZZA", "SANDWICH",
        "BUS", "TRAIN", "AIRPLANE", "BOAT", "BICYCLE", "TRUCK",
        "HOSPITAL", "STORE", "BANK", "PARK", "HOTEL", "RESTAURANT",
        "AIR", "ART", "BALL", "BEDROOM", "BIRTHDAY", "BLOOD",
        "BOTTLE", "BOX", "BRIDGE", "CARD", "CLASS", "CLOUD",
        "COAT", "CORNER", "CUP", "DINNER", "DREAM", "EARTH",
        "ENERGY", "FINGER", "FLOOR", "GLASS", "GRASS", "GROUND",
        "GROUP", "HAIR", "HILL", "HISTORY", "HOUR", "ISLAND",
        "LAKE", "LAW", "LEG", "LETTER", "LIBRARY", "LUNCH",
        "MAP", "MARKET", "MEDICINE", "OFFICE", "OIL", "PARTY",
        "PEN", "PENCIL", "RAIN", "RIVER", "ROCK", "SCIENCE",
        "SHIP", "SNOW", "SPACE", "STONE", "STORM", "SUMMER",
        "TABLE", "TEETH", "TELEPHONE", "TOWN", "TRAIN", "TREE",
        "TRIP", "TRUTH", "VALLEY", "VIDEO", "VILLAGE", "VOICE",
        "WALL", "WEATHER", "WEEKEND", "WIND", "WINE", "WINTER",
        "WOOD", "YARD", "ZOO",
    ],
    # ── Adjectives ───────────────────────────────────────────────────
    "adjectives": [
        "GOOD", "BAD", "BIG", "SMALL", "HAPPY", "SAD", "NEW", "OLD",
        "YOUNG", "HOT", "COLD", "WARM", "COOL", "RIGHT", "WRONG",
        "TRUE", "FALSE", "BEAUTIFUL", "UGLY", "PRETTY", "RICH",
        "POOR", "STRONG", "WEAK", "FAST", "SLOW", "QUICK", "EASY",
        "HARD", "DIFFICULT", "SOFT", "HARD", "LONG", "SHORT",
        "HIGH", "LOW", "FULL", "EMPTY", "CLEAN", "DIRTY", "WET",
        "DRY", "SMART", "STUPID", "SICK", "HEALTHY", "TIRED",
        "HUNGRY", "THIRSTY", "BUSY", "FREE", "READY", "SORRY",
        "AFRAID", "SCARED", "ANGRY", "MAD", "EXCITED", "BORED",
        "CRAZY", "DIFFERENT", "SAME", "IMPORTANT", "SPECIAL",
        "SAFE", "DANGEROUS", "QUIET", "LOUD", "DARK", "BRIGHT",
        "LIGHT", "HEAVY", "EARLY", "LATE", "SURE", "POSSIBLE",
        "IMPOSSIBLE", "BEST", "BETTER", "WORSE", "WORST",
        "CHEAP", "EXPENSIVE", "DEEP", "SHALLOW", "THIN", "FAT",
        "NICE", "TERRIBLE", "HORRIBLE", "WONDERFUL", "GREAT",
        "FUNNY", "SERIOUS", "SIMPLE", "COMPLEX", "HONEST",
        "FAIR", "KIND", "MEAN", "POLITE", "RUDE", "BRAVE",
        "SHY", "PROUD", "JEALOUS", "LUCKY", "NERVOUS", "CALM",
        "CONFUSED", "SURPRISED", "BROKEN", "DEAD", "ALIVE",
        "FAMOUS", "POPULAR", "NORMAL", "STRANGE", "WEIRD",
        "REAL", "FAKE", "COMFORTABLE", "PERFECT", "SWEET",
        "SOUR", "SPICY", "FRESH", "DELICIOUS", "UGLY",
        "WIDE", "NARROW", "THICK", "SMOOTH", "ROUGH", "SHARP",
        "BLACK", "WHITE", "RED", "BLUE", "GREEN", "YELLOW",
        "BROWN", "GRAY", "PINK", "PURPLE", "ORANGE",
        "INTERESTED", "BORED", "TIRED", "EXCITED",
    ],
    # ── Prepositions / Conjunctions ──────────────────────────────────
    "prepositions": [
        "AND", "BUT", "OR", "FOR", "WITH", "WITHOUT", "FROM", "TO",
        "IN", "ON", "AT", "OF", "ABOUT", "BY", "BETWEEN", "AFTER",
        "BEFORE", "DURING", "THROUGH", "AROUND", "OVER", "UNDER",
        "BEHIND", "BESIDE", "NEAR", "FAR", "SINCE", "UNTIL",
        "IF", "BECAUSE", "SO", "THAN", "ALSO", "AGAIN", "STILL",
        "JUST", "NOW", "THEN", "HERE", "THERE", "UP", "DOWN",
        "OFF", "AWAY", "BACK", "TOGETHER", "APART", "INSIDE",
        "OUTSIDE", "FRONT", "BEHIND", "NEXT", "BETWEEN",
        "ACROSS", "ALONG", "AMONG", "AROUND",
    ],
    # ── Numbers / Time ───────────────────────────────────────────────
    "numbers_time": [
        "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN",
        "EIGHT", "NINE", "TEN", "ELEVEN", "HUNDRED", "ZERO",
        "FIRST", "LAST", "NEXT", "ONCE", "HALF", "MORE", "LESS",
        "MANY", "MUCH", "FEW", "SOME", "ALL", "NONE", "EACH",
        "EVERY", "ANY", "OTHER", "SAME",
        "TODAY", "TOMORROW", "YESTERDAY", "NOW", "LATER", "SOON",
        "AGAIN", "OFTEN", "SOMETIMES", "ALWAYS", "STILL",
        "EARLY", "LATE", "YEAR", "WEEK", "MONTH",
        "MORNING", "AFTERNOON", "EVENING", "NIGHT",
        "MINUTE", "HOUR", "TIME", "PAST", "FUTURE",
        "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY",
        "SATURDAY", "SUNDAY", "WEEKEND",
        "SUMMER", "WINTER", "FALL", "SPRING",
        "JANUARY", "FEBRUARY", "MARCH", "APRIL", "JUNE", "JULY",
        "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
    ],
    # ── Greetings / Common phrases ───────────────────────────────────
    "phrases": [
        "HELLO", "YES", "NO", "PLEASE", "THANKYOU", "SORRY",
        "EXCUSE", "BYE", "OK", "FINE", "WELL", "REALLY",
        "MAYBE", "SURE", "ABSOLUTELY", "EXACTLY", "PERFECT",
        "WELCOME", "CONGRATULATIONS", "GOODBYE",
    ],
    # ── Additional useful signs ──────────────────────────────────────
    "extra": [
        "EXAMPLE", "REASON", "WAY", "THING", "STUFF", "KIND",
        "PART", "SIDE", "TOP", "BOTTOM", "MIDDLE", "CENTER",
        "BEGINNING", "MIDDLE", "END",
        "BEAUTIFUL", "UGLY", "RICH", "POOR", "HUNGRY", "FULL",
        "EMPTY", "BROKEN", "DEAD", "ALIVE", "STRONG", "WEAK",
        "SWEET", "SALTY", "HOT", "COLD",
        "NAME", "AGE", "ADDRESS", "NUMBER", "EMAIL",
        "FRIEND", "ENEMY", "STRANGER", "GUEST",
        "POWER", "STRENGTH", "SPEED", "SIZE",
        "FRONT", "BACK", "LEFT", "RIGHT", "STRAIGHT",
        "CLEAN", "DIRTY", "SAFE", "DANGEROUS", "COMFORTABLE",
        "EXPENSIVE", "CHEAP", "RICH",
        "IMPORTANT", "INTERESTING", "BORING", "EXCITING",
        "NATURAL", "ARTIFICIAL", "REAL", "FAKE",
        "TEMPORARY", "PERMANENT", "PRIVATE", "PUBLIC",
        "SAME", "OPPOSITE", "SIMILAR", "DIFFERENT",
        "HUMAN", "MACHINE", "NATURE",
        "GOVERNMENT", "POLITICS", "RELIGION",
        "HEALTH", "WEALTH", "EDUCATION", "KNOWLEDGE",
        "LANGUAGE", "SIGNS", "GESTURE",
    ],
}

# ── Canonical forms mapping (handles ASL naming conventions) ──────────
# Maps common words to how they appear in the ASL dataset
# e.g., "WANT" appears as "WANT1", "WANT2", "DONTWANT"
# This ensures we catch all variants

def normalize_asl_name(name: str) -> str:
    """Strip numeric suffixes from ASL class names: WANT1 -> WANT, EAT1 -> EAT."""
    return re.sub(r'\d+$', '', name).strip()

def build_search_set() -> set[str]:
    """Build a set of uppercase search terms from all curated words."""
    terms: set[str] = set()
    for category, words in SENTENCE_WORDS.items():
        for w in words:
            terms.add(w.upper().strip())
    return terms


def main() -> None:
    print("=" * 60)
    print("Selecting ~1000 sentence-formable classes")
    print("=" * 60)

    # Load full class list
    with open(FULL_CLASSES_PATH, "r") as f:
        all_classes: list[str] = json.load(f)
    print(f"  Total available classes: {len(all_classes)}")

    # Build search set
    search_terms = build_search_set()
    print(f"  Search terms (base words): {len(search_terms)}")

    # Match classes
    selected: list[str] = []
    selected_set: set[str] = set()
    matched_terms: dict[str, list[str]] = defaultdict(list)  # term -> matched classes

    for cls in all_classes:
        cls_upper = cls.upper()
        # Check exact match first
        if cls_upper in search_terms:
            if cls not in selected_set:
                selected.append(cls)
                selected_set.add(cls)
            matched_terms[cls_upper].append(cls)
            continue

        # Check if any search term is a prefix or contained in the class name
        # e.g., "WANT" matches "WANT1", "WANT2", "DONTWANT"
        for term in search_terms:
            # Match: term appears at the start (WANT1, WANT2)
            if cls_upper.startswith(term):
                # But avoid false matches: "CAN" shouldn't match "CANCEL"
                remainder = cls_upper[len(term):]
                if remainder == '' or remainder[0].isdigit() or '_' in remainder[:1]:
                    if cls not in selected_set:
                        selected.append(cls)
                        selected_set.add(cls)
                    matched_terms[term].append(cls)
                    break
            # Match: term appears in the middle (DONTWANT, ILIKETHAT)
            # More careful: only match if boundaries are reasonable
            # e.g. "WANT" in "DONTWANT" -> match
            idx = cls_upper.find(term)
            if idx > 0 and term in cls_upper:
                # Only match if the term is a meaningful sub-word
                # e.g., "WANT" in "DONTWANT" or "LIKE" in "DONTLIKE"
                # But not "AND" in "SANDWICH"
                # Simple heuristic: term must be >= 4 chars or at start/end of compound
                if len(term) >= 4 or cls_upper.startswith(term):
                    if cls not in selected_set:
                        selected.append(cls)
                        selected_set.add(cls)
                    matched_terms[term].append(cls)
                    break

    print(f"  Selected classes: {len(selected)}")

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)
    print(f"  Saved to: {OUTPUT_PATH}")

    # Save matched terms report
    report_path = OUTPUT_DIR / "selection_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Class Selection Report\n")
        f.write(f"{'=' * 60}\n")
        f.write(f"Total available: {len(all_classes)}\n")
        f.write(f"Total selected:  {len(selected)}\n\n")

        f.write(f"Matched terms ({len(matched_terms)}):\n")
        f.write(f"{'-' * 40}\n")
        for term in sorted(matched_terms.keys()):
            matches = matched_terms[term]
            f.write(f"  {term}: {len(matches)} -> {', '.join(matches[:5])}")
            if len(matches) > 5:
                f.write(f" ... +{len(matches) - 5} more")
            f.write("\n")

        # Unmatched search terms
        unmatched = [t for t in sorted(search_terms) if t not in matched_terms]
        if unmatched:
            f.write(f"\nUnmatched terms ({len(unmatched)}):\n")
            f.write(f"{'-' * 40}\n")
            for t in unmatched:
                f.write(f"  {t}\n")

    print(f"  Report saved to: {report_path}")

    # Print category stats
    print(f"\n  Category matches:")
    for category, words in SENTENCE_WORDS.items():
        cat_matches = sum(
            len(matched_terms.get(w.upper(), [])) for w in words
        )
        print(f"    {category}: {cat_matches} matches from {len(words)} terms")

    # Print sample of selected classes
    print(f"\n  Sample of selected classes (first 40):")
    for i, c in enumerate(selected[:40]):
        print(f"    {i:3d}: {c}")
    print(f"    ... ({len(selected)} total)")


if __name__ == "__main__":
    main()
