// Broadcasts used to learn and check the weights. `id` is the archive.org item, `ads` the
// breaks as seen in the video (minute:second, to within about 3 seconds), `end` where the
// labels stop. The recordings themselves are not included.
export const LEARN = {
  koth: { id: "2025-08-11-19-28-55", end: "28:33", ads: "0:00-0:03 5:48-7:43 15:31-18:03 24:27-25:58 26:53-28:33" },
  frosty: { id: "frosty-the-snowman-nbc", end: "29:50", ads: "8:01-9:03 14:53-17:08 23:03-24:03" },
  xfiles: { id: "youtube-RcEYmGuPMEc", end: "60:00", ads: "0:00-1:03 9:53-12:06 23:37-26:43 33:32-36:47 42:13-45:33 55:54-58:27" },
  kidswb: { id: "2025-03-22-13-00-50", end: "28:25", ads: "7:12-9:38 16:12-19:18 25:14-27:57" },
  edge: { id: "the-edge-of-night-march-16-1983-wabc-tv-7-with-original-commercials.", end: "29:28", ads: "0:00-0:58 4:33-6:14 10:21-11:24 16:13-17:46 23:11-24:31 27:11-28:14" },
  twas: { id: "twas-the-night-before-christmas-amc", end: "29:28", ads: "6:04-7:17 12:28-14:08 18:53-22:43 25:29-26:39" },
  liars: { id: "youtube-dQqDhoHRKVQ", end: "28:05", ads: "0:00-0:48 8:48-10:52 15:33-17:07 21:08-23:12" },
  wheel: { id: "wheel-of-fortune-3175-nov-19-1999", end: "29:50", unclear: "13:43-14:08", ads: "0:00-3:12 11:58-13:33 17:03-19:53 22:58-24:17 25:58-28:22 29:08-29:55" },
  judy: { id: "kolr-10-commercials-with-judge-judy-episode-do-not-block-worldwide", end: "34:20", ads: "0:13-1:12 1:38-3:13 15:58-18:33 21:33-24:05 26:08-29:28 31:37-33:13" },
};

// Never used for learning or for choosing settings.
export const CHECK = {
  feud: { id: "family-feud-may-16-2005-winner-take-all-tournament-finals-with-commercials", end: "28:00", ads: "7:53-9:52 12:23-15:22 18:38-21:17" },
  news: { id: "wpxi-nbc-nightly-news-february-1994", end: "27:50", ads: "5:18-6:17 11:28-13:17 16:03-18:12 22:08-24:17 27:03-27:55" },
  oprah: { id: "2025-03-20-18-40-33", end: "39:50", ads: "0:43-1:57 12:22-14:33 22:18-24:42 33:38-35:52" },
};
