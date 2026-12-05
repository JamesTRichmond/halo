"""Practice one case with the coach, then solve a second case unaided."""

# ruff: noqa: T201 - Printing is part of the command-line interface.

import argparse

from data import COACH, SKILLS, cases, message, user_turn
from evaluate import decode, parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--skill", choices=SKILLS, default="denominator")
    args = parser.parse_args()
    rows = [case for case in cases("dev") if case["skill"] == args.skill and case["mode"] == "hint"]
    first = rows[0]
    follow_up = next(case for case in rows[1:] if case["family"] != first["family"])

    generate = decode(args.model, args.revision, 1)
    print(first["scene"])
    attempt = input("\nWhat's your initial reasoning? ").strip()
    if not attempt:
        attempt = "Please give me a hint."
    chat = [message("system", COACH), message("user", user_turn(first, attempt))]
    text = next(generate([chat], 31))
    response = parse(text)
    if response is None:
        raise RuntimeError("The coach did not produce a valid response. Retry before moving to the follow-up.")
    print(f"\nCoach: {response['response']}")
    if input("\nPress Enter to continue or type worked for the worked example: ").strip().lower() == "worked":
        chat.extend([message("assistant", text), message("user", "Please give me the worked answer as JSON.")])
        response = parse(next(generate([chat], 47)))
        if response is None:
            raise RuntimeError("The coach did not produce a valid worked response.")
        print(response["response"])

    print(f"\nNew problem\n{follow_up['scene']}")
    input("\nWrite your reasoning before viewing the answer: ")
    print(f"\nAnswer key: {follow_up['answer']}")


if __name__ == "__main__":
    main()
