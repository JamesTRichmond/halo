"""Scenario families authored for training and development."""

# Each row names a setting, outcome and two groups for a rate comparison.
TRAIN_RATES = (
    ("repair", "repair depots", "repeat repairs", "jobs", "North", "South"),
    ("mail", "mail campaigns", "replies", "letters", "Oak", "Elm"),
    ("cycling", "cycling events", "withdrawals", "starters", "Hill", "Coast"),
    ("market", "street markets", "refunds", "sales", "Saturday", "Sunday"),
    ("choir", "choir auditions", "invitations", "applicants", "Morning", "Evening"),
    ("app", "app releases", "error reports", "sessions", "Amber", "Indigo"),
    ("bakery", "bakery counters", "waste items", "items baked", "East", "West"),
    ("museum", "museum tours", "late arrivals", "bookings", "Studio", "Gallery"),
    ("shipping", "packing lines", "damaged parcels", "shipments", "Line One", "Line Two"),
    ("games", "board game events", "no-shows", "reservations", "Rook", "Bishop"),
)
DEV_RATES = (
    ("pool", "swimming lessons", "switch requests", "registrations", "Day", "Night"),
    ("print", "print services", "reprints", "orders", "Main", "Annex"),
    ("bus", "bus routes", "complaints", "trips", "Red", "Blue"),
    ("garden", "garden plots", "failed seedlings", "plantings", "Creek", "Pond"),
    ("library", "library branches", "overdue returns", "loans", "Pine", "Cedar"),
)

# Context, exposure, outcome and a plausible pre-existing common cause.
TRAIN_CAUSES = (
    ("notebooks", "new notebooks", "higher test scores", "prior grades"),
    ("lighting", "desk lamps", "fewer proofreading errors", "shift assignment"),
    ("running", "training plans", "faster race times", "prior running mileage"),
    ("language", "flashcard apps", "higher vocabulary scores", "prior language study"),
    ("commute", "cycling to work", "higher energy ratings", "baseline activity level"),
    ("forecast", "weather notifications", "fewer missed outings", "planning habits"),
    ("practice", "ceramic workshops", "fewer defects", "years of pottery experience"),
    ("typing", "split keyboards", "higher typing speed", "prior typing proficiency"),
    ("scheduling", "shared calendars", "fewer missed tasks", "team size"),
    ("interview", "practice interviews", "more callbacks", "prior work experience"),
)
DEV_CAUSES = (
    ("water", "watering timers", "larger plants", "hours of sunlight"),
    ("framing", "picture templates", "better framing accuracy", "prior framing experience"),
    ("audio", "sound panels", "cleaner recordings", "studio budget"),
    ("cooking", "meal plans", "lower grocery waste", "household size"),
    ("reading", "reading groups", "higher comprehension", "prior reading frequency"),
)

# The claim and a concrete comparison that can distinguish it from a rival explanation.
TRAIN_EVIDENCE = (
    ("layout", "A new shelf layout reduced shopping time", "time shoppers on both layouts with the same list"),
    ("tickets", "A reminder reduced missed appointments", "compare random reminder and no-reminder bookings"),
    ("signs", "New signs reduced wrong turns", "assign similar visitors to routes with and without the signs"),
    ("shoes", "A shoe insert reduced slips", "test both inserts on the same wet surface"),
    ("storage", "A new tray kept fruit fresh longer", "randomly split one batch of fruit between both trays"),
    ("packing", "Foam dividers reduced breakage", "ship identical parcels with and without dividers"),
    (
        "microphone",
        "A new microphone improved word recognition",
        "score identical recordings made with both microphones",
    ),
    ("counters", "An extra checkout shortened queues", "compare matched periods with and without the extra checkout"),
    ("guide", "A guide improved assembly accuracy", "score random groups assembling the same kit with either guide"),
    ("shelf", "A cover reduced dust buildup", "compare covered and uncovered shelves in the same room"),
)
DEV_EVIDENCE = (
    (
        "font",
        "A different font reduced reading mistakes",
        "compare mistakes on identical text randomized across fonts",
    ),
    ("bottles", "A different lid reduced leaks", "shake identical filled bottles with both lids"),
    ("footpaths", "A new path shortened journeys", "time both routes between the same start and finish"),
    ("shade", "An awning kept a room cooler", "compare matched hours with and without shade"),
    (
        "instructions",
        "A diagram improved furniture assembly",
        "compare randomized groups assembling identical furniture",
    ),
)
