# Gameplay event search

Type what happened in one of your GTA 6 recordings, for example **"lost the cops, then crashed right after"**. The program finds that moment and cuts the clip. If it never happened, it says **no match** and shows the closest thing it has.

Everything runs on your own computer. The video model is optional: Google's Gemini (needs a key) or a free local model through Ollama.

## Start

```sh
brew install uv            # once, if you don't have it
sh setup.sh                # downloads about 500 MB of packages and small models, checks that it all works
uv run gsearch demo        # draws a pretend recording, indexes it, scores it, searches it
```

It needs macOS 15 or newer, or Linux. If the connection breaks during setup, run `sh setup.sh` again: it goes on from where it stopped.

Then your own recordings:

```sh
uv run gsearch web                           # opens the page at http://127.0.0.1:8321
```

Open "Recordings", press "Choose videos" and pick them. If a pen drive with PS5 recordings is plugged in, the window opens in the right folder. Leave the drive in afterwards, because clips are cut from the original files. The first time macOS asks whether Terminal may read the drive: say yes.

The same without the page:

```sh
uv run gsearch add ~/Movies/session.mp4      # a file, or a whole folder
uv run gsearch find lost the cops then crashed
```

PS5 recordings in HDR are fine. The program turns them into normal colours itself, the way the console does for its own screenshots.

## What it finds

| Read off the screen, no AI model needed | Needs a video model |
|---|---|
| Crime reported, wanted level started, went up, cleared, busted, wasted, mission failed, police chase, escaped the police | Crash, vehicle flipped, explosion, landed in water, shootout, and free text such as "driving on the beach at night" |

Without a video model, very loud bangs are shown as "possible" crashes, explosions and shootouts, never as certain ones. The same goes for a crash after which the game itself says that the engine is damaged.

**Mission passed cannot be found yet.** GTA 6 shows no words for it, only a guitar riff. The program says so instead of answering "no match".

## Choose a video model

Open the settings with `open -e .env` (made by `setup.sh`) and pick one. Never put a key anywhere else.

* **Gemini**: put your key after `GEMINI_API_KEY=`. An hour of footage should cost about $0.70 with `gemini-3.5-flash-lite` (an estimate from the price list, not a measurement). `MAX_USD_PER_HOUR` stops it at a limit you choose. On the free plan Google may use your clips to improve its products.
* **Ollama**: free and private, but slower, and it sees 16 still pictures per clip instead of the video. Open "Recordings" and press "Set up the free video model", or run `uv run gsearch model`. On a Mac with Homebrew this installs or updates Ollama, downloads `qwen3.5:4b` (a few GB) and shows it a test picture. Recordings that were read before get a button "Let the video model watch it".

Then run `gsearch add` on the same file again. Only the missing steps are done.

## Post to YouTube

```sh
uv run gsearch post suggest          # finds moments worth posting, writes a title, a text and picks a thumbnail
uv run gsearch post make 2 23:29 24:12   # or choose the clip yourself: recording, from, to
uv run gsearch post save 1 --to ~/Desktop   # clip, thumbnail and text as files, to upload them by hand
uv run gsearch post upload 1         # uploads it after you say yes. Private, unless you choose otherwise
```

Or use the page: `uv run gsearch web`, then "Post to YouTube". There you change the title and the text, choose another thumbnail, and press Upload. Every search result also has a "Make a post" button.

The video model writes the words and picks the picture. Read them before you post: a small model often misses the joke. Without a model you get plain words from simple rules, and the suggestions come from stars and sounds alone, so funny moments are easily missed. Choose those yourself.

To upload from here, connect your channel once:

1. Open [Google's setup page for personal use](https://console.cloud.google.com/auth/overview/personal) with the Google account of your channel. Choose "Desktop app", accept the terms and download the JSON file.
2. In the same project, turn on the [YouTube Data API v3](https://console.cloud.google.com/apis/library/youtube.googleapis.com).
3. Put your channel's name in `.env`, for example `YOUTUBE_CHANNEL=@yourname`, so that nothing can go to another channel.
4. Run `uv run gsearch youtube connect ~/Downloads/THE_FILE.json` and say yes in the browser.

* The permission stays in `data/youtube` on your computer. `gsearch youtube disconnect` forgets it.
* At most three uploads in 24 hours (`YOUTUBE_PER_DAY`), because many at once look like spam.
* An upload that was cut off goes on where it was, and the same post is never uploaded twice.
* YouTube takes your own thumbnails only after you have confirmed a phone number at [youtube.com/verify](https://www.youtube.com/verify).
* If the car radio plays a real song, YouTube may mute the clip or show ads for the song's owner. Turn the radio off in the game's settings to be safe.

## How it works

```mermaid
flowchart LR
  V[Recording] --> P[Cut into parts<br>if over an hour]
  P --> S[Read stars and banners<br>1 or 5 looks a second]
  P --> A[Listen: thuds, bangs,<br>gunfire, speech]
  P --> M[Watch the movement:<br>driving, walking, menus]
  S --> R[Rules]
  A --> W[Choose 10 to 15 s windows<br>at most 15 min per hour]
  M --> W
  S -- police chases --> W
  W --> L[Video model:<br>what happens here?]
  P --> D[Video model, quick look:<br>describe every half minute]
  D -- moments worth a look --> W
  R --> T[(Timeline in Postgres)]
  L --> T
  D --> T
  Q[Your sentence] --> Y[Steps in order]
  Y --> F[Match against the timeline]
  T --> F
  F --> C{Check the clip}
  C -->|yes| O[Clip and the proof]
  C -->|no| N[No match, and the closest]
```

* **Stars** tell most of the story. White: the police see you. Grey: they are on their way, or looking for you. Red, or only a red outline: they lost you, but the area is still hot, which is what "lost the cops" means here. White outline: a crime was reported, nobody knows by whom.
* **Looks** adapt by themselves: one a second while nothing is there, five a second when something appears, going back to where it began, so the first moment is exact. Neighbouring looks outvote a single misreading.
* **Where to look closely** is decided by many small signs together: deep thuds (a real crash makes one even when sirens and music cover everything else), bangs, gunfire, the game's own notes, a police chase, and what the quick look noticed. Signs count half while the player stands or walks, and the sounds of menus and of the big words don't count.
* **Order** is checked exactly: "right after" means within 20 seconds, "then" within 3 minutes, never across two recordings or across a hole in one.
* **Every step can stop and carry on.** Run the same command again after a crash, a full disk or a lost connection. Answers that were paid for are kept.
* **Right and wrong buttons** under a clip teach it: a wrong clip is not shown again for that search, a right one becomes a label for scoring.

All that is specific to GTA 6 (positions, words, sounds, event names) is in [`profiles/gta6.toml`](src/gameplay_search/profiles/gta6.toml).

## Scores

Measured on 30 and 31 December 2026.

**Read off the screen, without a video model**

| Test | Result |
|---|---|
| Star reader on 4,092 real star rows, many collected while building it | 4,091 right |
| Two and a half hours of the author's own PS5 recordings, one look every 3 to 9 seconds (2,070 looks) | stars only seen where there were stars |
| A red outlined star, 951 looks in a row on changing backgrounds | 944 right |
| 2,064 of them made brighter, darker, blurred, compressed, shifted or resized (15 ways) | at least 98.5% right each time |
| Ten and a half minutes of real play: two chases that end in Busted, an escape by boat, a Wasted | 16 of 16 events found, one false start at a cut in the footage |
| The real Busted, Wasted and Failed letters on 50 real pictures, in two brightnesses | 300 of 300 read, none seen on normal pictures |
| Pretend recording of 72 minutes, 336 events | 336 found, none invented |
| Simulated misreadings: one look in ten missed, one in fifty wrong | events still 99% right (F1) |
| Nine searches, four of them for things that never happened | all nine right |

**Crashes, flips and explosions on real footage**

| Step | Result |
|---|---|
| Is the moment in one of the clips chosen for the video model? 11 events marked by hand | 10 of 11 |
| Does the video model recognise it? | depends on the model, see below |

The smallest local model (Qwen3-VL 2B, 1.5 GB) saw a real explosion but also invented flips and a shootout in the same clip. Use the 4B or 8B version, or Gemini. Neither has been measured on real footage yet.

**HDR**: converted pictures are 1.7 to 3 of 255 steps off from the console's own normal screenshots.

The real pictures belong to Rockstar Games, so they are not in this project. A pretend recording is easier than a real one: expect lower numbers on your own footage, and measure them as described below.

## Score it on your own footage

1. Open the page, go to Recordings and choose "Label it by hand". Press a key when something happens.
2. `uv run gsearch score events` prints found, missed and invented events, and at which step each missed one got lost.
3. Write searches with their right answers in a file (see [`docs/questions-example.toml`](docs/questions-example.toml)) and run `uv run gsearch score searches FILE`. Include searches for things that never happened: refusing those counts too.
4. `uv run gsearch score history` shows whether your last change helped.

Label one recording for trying things out and keep another one untouched for the final score.

## Tests

```sh
uv run pytest
```

They draw their own short recordings, use a throw-away database, and talk to pretend Gemini, Ollama and YouTube servers. `test_real_play.py` replays what the program read in real GTA 6 play, without the pictures.

## Limits

* Positions were measured on 16:9 pictures. If a setting moves the stars, the program notices and finds them by itself. Banners and notes are only looked for in their usual place.
* English game text. Other languages: add the words to the profile, next to the English ones.
* Words like "without" and "never" are not understood in a search. The page says so when you use them.
* Gemini and uploading to YouTube have been tested against pretend servers only, because the real ones need your key and your sign-in.

## What is inside

| File | Job |
|---|---|
| `media.py` | everything that uses ffmpeg |
| `stars.py`, `screen.py` | reading stars and words, and deciding how often to look |
| `sound.py` | naming sounds, writing down speech |
| `rules.py` | from stars and words to events |
| `windows.py`, `vision.py`, `combine.py` | choosing clips, asking the video model, joining all sources |
| `indexer.py`, `db.py`, `schema.sql` | the steps from file to timeline, safe to repeat |
| `query.py`, `search.py` | from sentence to steps to clip, or no match |
| `publish.py`, `youtube.py` | from events to a post with title, text and thumbnail, and up to your channel |
| `evaluate.py` | scores and their history |
| `web.py`, `static/index.html`, `cli.py` | the page and the command |
| `demo.py` | draws the pretend recording |

Ideas for later are in [`docs/ideas-to-try.md`](docs/ideas-to-try.md). What turned out differently from the design is in [`docs/changes-from-design.md`](docs/changes-from-design.md).

## Credits

Sound names: [CED](https://github.com/RicherMans/CED) through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). Speech: OpenAI's Whisper (base, English) and Silero VAD. Screen text: [RapidOCR](https://github.com/RapidAI/RapidOCR). Sentence matching: [WordLlama](https://github.com/dleemiller/WordLlama). Database: Postgres and [pgvector](https://github.com/pgvector/pgvector) through [pgembed](https://pypi.org/project/pgembed/). Typeface: [Overpass](https://github.com/RedHatOfficial/Overpass) (SIL Open Font License).

Grand Theft Auto is a trademark of Take-Two Interactive. This project is not connected to Rockstar Games and contains no game pictures or sounds.
