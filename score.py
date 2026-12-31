"""Turns the model's output and the person's habits into one addiction risk score.

  model        rule_model.pkl, averaged over screen times up to 2 hours either way, so that a small
               change in screen time can't make the score jump
  habits       a weighted average of simple habit scales, set by hand (habit_parts below)
  teenagers    teen_model.pkl takes the place of rule_model.pkl up to age 15, and counts for part of the
               score at 16 and 17 (teen_part), so there is no big drop at 18. A teenager never scores lower than the adult score
               for the same answers, so getting older never raises the score
  age          every year younger raises the score a little, every year older lowers it, with
               no change at TYPICAL_AGE or when age is left blank. Also set by hand (AGE_STEP)

MODEL_SHARE sets how much the model counts, and the habits get the rest. After changing it, run
rule_model.py again to see how often the score is right.
"""
import numpy as np

MODEL_SHARE = 0.7
TEEN_MODEL_SHARE = 0.5   # lower, because most levels in the teen file are close to the top
TYPICAL_AGE = 27   # the middle age in train.csv
AGE_STEP = 0.04    # larger makes age matter more, 0 switches it off

TEEN_TYPICAL_AGE = 16    # the middle age in the teen file

# Nearby screen times and how much each one counts.
NEARBY = {-2: 1 / 9, -1: 2 / 9, 0: 3 / 9, 1: 2 / 9, 2: 1 / 9}

# Each scale gives 0 (no concern) to 100 (high concern) between the listed points.
SCREEN = ([0, 2, 4, 7, 10, 14], [0, 10, 35, 70, 92, 100])
LEISURE = ([0, 2, 4, 6, 8], [0, 30, 60, 85, 100])
LOST_SLEEP = ([0, 1, 2, 4], [0, 30, 60, 100])

# "What moved the score" compares each answer with these. Anything not listed is compared with blank.
HEALTHY = {"age": TYPICAL_AGE, "daily_screen_time_hours": 2, "weekend_screen_time": 2, "social_media_hours": 0.5,
           "gaming_hours": 0.5, "sleep_hours": 8, "notifications_per_day": 50, "app_opens_per_day": 30,
           "stress_level": "Low", "academic_work_impact": "No"}


def healthy(a):
    """What to compare this person's answers with. Under 18, age is compared with a typical teenager's."""
    return {**HEALTHY, "age": TEEN_TYPICAL_AGE} if a["age"] is not None and a["age"] < 18 else HEALTHY


def habit_parts(a):
    """(habit, weight, 0 to 100) for every habit the person answered."""
    child = a["age"] is not None and a["age"] < 18
    sleep_needed = 8 if child else 7   # hours a night recommended for teenagers and adults
    parts = []

    def add(habit, weight, value):
        parts.append((habit, weight, float(value)))

    daily = a["daily_screen_time_hours"]
    if daily is not None:
        # An hour of work or study counts as three quarters of an hour.
        add("daily screen time", 7, np.interp(daily - 0.25 * min(a["work_study_hours"] or 0, daily), *SCREEN))
    if a["weekend_screen_time"] is not None:
        add("weekend screen time", 1.5, np.interp(a["weekend_screen_time"], *SCREEN))
    if a["social_media_hours"] is not None or a["gaming_hours"] is not None:
        used = [n for n, key in (("social media", "social_media_hours"), ("gaming", "gaming_hours")) if a[key]]
        add(" and ".join(used), 3, np.interp((a["social_media_hours"] or 0) + (a["gaming_hours"] or 0), *LEISURE))
    if a["sleep_hours"] is not None:
        add("too little sleep", 2, np.interp(sleep_needed - a["sleep_hours"], *LOST_SLEEP))
    if a["academic_work_impact"] is not None:
        add("phone use getting in the way of studies or work", 1.5, 100 if a["academic_work_impact"] == "Yes" else 0)
    if a["stress_level"] is not None:
        add("stress", 0.5, {"Low": 0, "Medium": 50, "High": 100}[a["stress_level"]])
    if a["notifications_per_day"] is not None:
        add("notifications", 0.5, np.interp(a["notifications_per_day"], [0, 250], [0, 100]))
    if a["app_opens_per_day"] is not None:
        add("opening apps often", 0.5, np.interp(a["app_opens_per_day"], [0, 180], [0, 100]))
    return parts


def habit_score(a):
    """0 to 100, or None if no answer says anything about habits."""
    parts = habit_parts(a)
    if not parts:
        return None
    return sum(w * v for _, w, v in parts) / sum(w for _, w, _ in parts)


def concerns(a):
    """The habits that stand out, most important first."""
    high = [p for p in habit_parts(a) if p[2] >= 60]
    return [habit for habit, _, _ in sorted(high, key=lambda p: -p[1] * p[2])][:4]


def teen_part(age):
    """How much of the score comes from the teen model: all of it up to 15, none from 18."""
    return 0.0 if age is None else float(np.interp(age, [15, 18], [1, 0]))


def adjust_for_age(score, age, typical=TYPICAL_AGE):
    """Move a 0 to 1 score up for younger people and down for older ones. It stays within 0 to 1."""
    if age is None:
        return score
    score = min(max(score, 0.001), 0.999)
    odds = np.log(score / (1 - score)) + AGE_STEP * (typical - min(max(age, 8), 70))
    return float(1 / (1 + np.exp(-odds)))


def smoothed(predict, people):
    """The model's answer for each person, averaged over nearby screen times."""
    rows, owner, weight = [], [], []
    for i, a in enumerate(people):
        hours = a["daily_screen_time_hours"]
        for step, share in ({0: 1} if hours is None else NEARBY).items():
            rows.append(a if hours is None else {**a, "daily_screen_time_hours": min(max(hours + step, 0), 24)})
            owner.append(i)
            weight.append(share)
    return np.bincount(owner, weights=np.asarray(predict(rows), dtype=float) * weight, minlength=len(people))


class Scorer:
    """Scores people with the loaded models. Each one takes a list of answers and returns 0 to 1."""

    def __init__(self, predict, predict_teen=None):
        self.predict = predict
        self.predict_teen = predict_teen

    def scores(self, people):
        adult = smoothed(self.predict, people)
        teen = smoothed(self.predict_teen, people) if self.predict_teen else adult
        result = []
        for a, adult_model, teen_model in zip(people, adult, teen):
            habits, age = habit_score(a), a["age"]

            def combine(model, share, typical):
                score = model if habits is None else share * model + (1 - share) * habits / 100
                return adjust_for_age(score, age, typical)

            score = combine(adult_model, MODEL_SHARE, TYPICAL_AGE)
            part = teen_part(age) if self.predict_teen else 0
            if part:
                teen_score = max(score, combine(teen_model, TEEN_MODEL_SHARE, TEEN_TYPICAL_AGE))
                score = part * teen_score + (1 - part) * score
            result.append(score)
        return np.array(result)
