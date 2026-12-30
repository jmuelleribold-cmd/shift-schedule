# Facts for `set`

One JSON object with only the parts that are new. Names that are already there are updated, new ones are
added. If something is wrong, nothing is saved and the message says what to correct.

```json
{
  "title": "Cafe Example",
  "language": "de",
  "period": {"start": "2027-01-04", "end": "2027-01-31"},
  "jobs": [
    {"name": "Service", "need": [
      {"days": "Mon-Fri", "from": "08:00", "to": "16:00", "people": 1},
      {"days": "Sat,Sun", "from": "09:00", "to": "18:00", "people": 2, "max": 3}
    ], "dates": {"2027-01-06": "closed"}},
    {"name": "Kitchen", "need": [{"days": "daily", "from": "10:00", "to": "18:00", "people": 1}], "who": ["Ben"]}
  ],
  "people": [
    {"name": "Anna", "hours": 30, "week": {"Mon-Fri": "08:00-16:00", "Sat": "off"}},
    {"name": "Ben", "hours": 40, "shifts": [4, 5], "week": "always",
     "dates": {"2027-01-11..2027-01-15": "off", "2027-01-20": "12:00-18:00"}}
  ],
  "rules": {"days_in_a_row": 5, "free_days_a_week": 2}
}
```

## General

- Days: `Mon` to `Sun`, `Mon-Fri`, `Sat,Sun`, `daily`. Dates: `2027-01-05` or `2027-01-05..2027-01-09`.
- Times: `22:00-06:00` is a night. It belongs to the day it starts. A shift can end at 12:00 the next day at the
  latest. Times count in quarters of an hour.

## people

| Part | Meaning |
|---|---|
| `hours` | The most hours in a calendar week (Monday to Saturday counts as a whole week). Leave it out if the owner gave none (then `usual_hours` counts), and never take it from hours worked in an old schedule |
| `shifts` | Number of shifts a week, `[least, most]` |
| `week` | When they can work. A new `week` replaces the old one; days that are not listed are off. A whole day is `"00:00-24:00"`: `{"Fri-Sun": "00:00-24:00"}`. `"always"` only if the owner said so |
| `dates` | Single dates that differ from the week: a time or `"off"`. `null` removes the entry |
| `level` | `beginner`, `normal` or `expert` |
| `likes` | `{"jobs": [...], "people": [...]}`: wishes, not rules |

`"name": "*"` means everybody who is already there: `{"name": "*", "week": "always"}` after the owner said so.

There is one time a day. With two ("08:00-12:00 and 16:00-20:00"), ask which one counts.

## jobs

| Part | Meaning |
|---|---|
| `need` | How many people, when. Replaces the job's old need. Entries that overlap add up, like an early and a late shift |
| `max` | The most people at once, if the owner wants room above `people`. Without it exactly `people` are there; shifts overlap only where it does not work otherwise |
| `dates` | Single dates that differ: `"closed"` or a list like `need` without `days` |
| `who` | Who can do this job. Leave it out if everybody can |
| `kind` | `opening` or `closing`: a task directly before or after somebody's normal shift |
| `unpopular` | `true`: shared out fairly |

## rules

| Rule | Without an entry |
|---|---|
| `shortest_shift`, `longest_shift` (hours) | 3 and 8 |
| `rest_hours` between two shifts | 11 |
| `days_in_a_row` at most | no limit |
| `free_days_a_week` at least | none |
| `most_weekend_days` in the period | no limit |
| `beginner_needs_expert` | false |
| `shifts_follow_need`: every `need` is one shift that is worked as a whole, from its start to its end | false |
| `usual_hours`: the most hours a week for people without `hours` | 40 |
| `fill_hours`: everybody should reach their hours (a contract), even with more people than needed | false |
| `hours_per`: `hours` and `shifts` count per `week` or per `period` | week |

`null` removes a rule. These are not legal advice; the owner knows which rules apply to them.

If the owner names fixed shift times ("early 06:00-14:00, late 14:00-22:00") as the need, set
`shifts_follow_need` to `true`, so nobody gets a shift from 07:15 to 13:30. The two rules for the length of a
shift do not count then, but no shift gets longer than 16 hours (or `longest_shift`, if that is more): for a need
around the clock, enter the shifts as separate needs. Never set it if a need covers the whole opening time.

If somebody has to stay for the whole evening and it is longer than 8 hours, the default for `longest_shift` is in
the way. Ask for that together with the other open questions instead of letting `solve` fail first.

## The rest

- `fixed`: `[{"person": "Ben", "date": "2027-01-04", "from": "08:00", "to": "16:00", "job": "Service"}]`.
- `shared`: at least so many people in total over several jobs, whatever they do: `[{"name": "Floor", "jobs": ["Service", "Bar"], "need": [...]}]`.
- `ratios`: `[{"left": "Service", "op": ">=", "right": "Bar", "plus": 0}]`. Never fewer in Service than in the Bar.
- `remove`: `{"people": ["Ben"], "jobs": [], "fixed": true}` (`true` removes all fixed shifts).
- `rename`: `{"people": {"Ana": "Anna"}, "jobs": {}}`. A renamed person keeps their shifts.
- `language`: of the Excel and PDF files (`en`, `de`, `fr`, `es`).
