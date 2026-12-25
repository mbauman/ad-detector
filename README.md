# Ad detector

A web page that listens through the microphone and guesses whether the TV is playing an ad.
Everything runs in the browser, with no dependencies and no build step.

## Run it

    python3 -m http.server 8000 --bind 127.0.0.1

Open <http://localhost:8000>. Opening `index.html` directly won't work, and browsers only allow
the microphone on `localhost` or `https://`, so using it on a phone needs HTTPS hosting.

## How it works

- `js/capture-worklet.js` collects microphone samples on the audio thread.
- `js/features.js` measures seven cues over the last 10 seconds, such as loudness compared with
  the last 5 minutes, how much the volume varies, pauses, and a steady beat.
- `js/model.js` combines them with logistic regression. The starting weights are hand-picked
  guesses. Each labelled example refits them for your TV, room, and shows.
- `js/app.js` runs the page. Examples (seven numbers each, no audio) are kept in `localStorage`.

## Limits

- The starting weights have not been measured against real broadcasts. Teach it with a mix of
  ads and shows.
- It judges how things sound, not what is said. Music shows, sports, and trailers can look like
  ads, and quiet ads can look like shows.
- The 10-second window means it reacts several seconds after a break starts or ends.

## Test

    node --test
