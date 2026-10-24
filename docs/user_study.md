# User study protocol

Known-item search study for plan §12: can people find a photo they have just seen faster with FindYourPhoto than by browsing? About 30 minutes per participant.

## Before the first session

- **Approval:** check with the lecturer that a small, anonymous usability study is acceptable (brief §17).
- **Participants:** 8–12 people who keep their own photo collections (at least 6). Give them ids **P01, P02, … in order and do not skip numbers**: odd ids browse first and even ids search first, so consecutive ids keep the two orders balanced.
- **Laptop:** charged, notifications off, browser in full screen. The repository folder needs `models/`, `study_gallery/` (pre-indexed) and `study_gallery_key.csv`.
- **Pilot:** run one complete session yourself or with a friend as **P00** to check the timing. P00's log is practice only: delete `study_logs/P00.jsonl` before copying the logs to Drive.

Start the study app (it opens in the browser and checks the index first):
```
python -m app.study --models models --gallery study_gallery --key study_gallery_key.csv
```

## Each session

1. **Information and consent.** Read or hand over the information below, answer questions, and only continue if the participant agrees.
2. **Setup screen (experimenter).** Type the participant id, tick the consent box, press **Start session**, then hand over the laptop.
3. **Instructions.** The participant reads the instructions on screen and starts the practice round.
4. **Rounds.** 1 practice round (search, not scored), then 2 browsing rounds and 6 search rounds in the counterbalanced order. In every round:
   - the photo is shown for 10 s;
   - the participant counts backwards out loud in steps of 7 for 30 s (make sure they actually count);
   - they have 2 minutes to find the photo by searching (up to 4 descriptions) or by browsing pages of thumbnails;
   - a wrong pick says so and the clock keeps running; **Give up** ends the round.
5. **Questionnaire** on screen (SUS plus five short questions), then **Submit answers**.
6. Press **New participant** before the next person.

**While they work:** stay out of sight of the screen and do not suggest descriptions, point at photos or say whether they are close. If asked "what should I type?", answer "describe the photo however you would naturally". Technical problems are the only reason to step in.

**If the app crashes:** restart it and enter the same participant id. The session continues with the next round; the interrupted round is excluded from the analysis.

## Information for participants (read or hand over)

> This study tests a photo search tool built for a university Deep Learning project. You will see a photo for a few seconds, count backwards for half a minute, then try to find the photo among 10,000 public photos, either by describing it in your own words or by looking through pages of thumbnails. There are 9 short rounds and a questionnaire, about 30 minutes in total.
>
> The photos come from public research datasets; none of your own photos are used. We record an anonymous participant number, what you type, your clicks and timings, and your questionnaire answers. Nothing else about you is recorded, and the results are only used, anonymously, in the project report.
>
> Taking part is voluntary. You can stop at any time without giving a reason, and your data will then be deleted on request.

## After all sessions

1. Copy the laptop's `study_logs` folder (one `.jsonl` file per participant, without P00) to `MyDrive/FindYourPhoto/results/user_study/logs/`.
2. Run notebook `07_user_study_analysis` on an L4.
3. Keep `study_gallery_key.csv` and the logs off GitHub; `.gitignore` already excludes them.

## Optional: free use on the participant's own photos (plan §12.3)

Only with lecturer approval and on the participant's own laptop. They install the app (README), open a folder of their own photos with `python -m app.main`, and search freely for about 10 minutes. **Nothing is logged by the app.** Collect only the same SUS questions (on paper or a form) and anything they choose to tell you, such as how long indexing took and what did not work. Report it separately, as qualitative evidence.
