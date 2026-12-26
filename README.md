# Ad detector

A web page that listens through the microphone and guesses whether the TV is playing an ad.
Everything runs in the browser, with no dependencies and no build step.

## Run it

    python3 -m http.server 8000 --bind 127.0.0.1

Open <http://localhost:8000>. Opening `index.html` directly won't work, and browsers only allow
the microphone on `localhost` or `https://`, so using it on a phone needs HTTPS hosting.

## How it works

- `js/capture-worklet.js` collects microphone samples on the audio thread.
- `js/features.js` measures nine cues once a second. Most compare the sound now with how this
  programme has sounded over the last five minutes, because no single sound means "ad" everywhere.
- `js/cadence.js` listens for the rhythm of a break: cuts 15 or 30 seconds apart.
- `js/model.js` turns the cues into a score, then into a verdict that allows for how long shows
  and breaks usually last. Your own examples adjust the weights.
- `js/weights.js` holds weights learned from nine recorded broadcasts by `tools/train.js`.
- `js/app.js` runs the page. Examples (nine numbers each, no audio) are kept in `localStorage`.

## Accuracy

Checked on three broadcasts that were not used for learning (Family Feud 2005, NBC Nightly News
1994, a 1995 talk show), each played straight and through a simulated room with echo and noise:

| | Previous version | This version |
|---|---|---|
| Ad time recognised | 34% | 64% |
| Show time recognised | 92% | 88% |
| Verdict changes (about 46 real ones) | 176 | 62 |

It varies a lot by programme. It caught most of the ads in the game show and the talk show, but
missed nearly all of them in the news, and does poorly on some dramas. None of this has been
measured with a real microphone.

## Limits

- It needs 20 seconds of sound before the first answer, and works better after a few minutes.
- It often takes 10 to 30 seconds to notice a break, and sometimes misses one.
- Most of the learning material is American, from 1983 to 2025.

## Development

    node --test test/
    node tools/train.js <dir>         # relearn the weights; see the file for the audio format
    node tools/train.js <dir> check   # accuracy on the held-out broadcasts

`tools/recordings.js` lists the broadcasts and where their breaks are. The recordings are not
included.
