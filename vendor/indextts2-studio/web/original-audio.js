/* 台本与时间轴共用原录音的时间码和声道判定。 */
window.OriginalAudio = (() => {
  function ranges(lines) {
    const result = new Map();
    const timed = lines.filter(l => l.kind !== "tag" && Number.isFinite(l.t0) && l.t0 >= 0)
      .sort((a, b) => b.t0 - a.t0);
    let previous = Infinity, next = Infinity;
    for (const line of timed) {
      if (line.t0 < previous) next = previous;
      previous = line.t0;
      result.set(line.uid, {start: line.t0, end: line.t1 > line.t0 ? line.t1 : next});
    }
    return result;
  }

  function direction(frames) {
    let left = 0, right = 0, active = 0;
    for (const frame of frames) {
      if (frame === "L") left++;
      if (frame === "R") right++;
      if (frame !== ".") active++;
    }
    if (active < 3) return "";
    const both = Math.min(left, right) >= Math.max(3, .15 * active);
    if (both && frames.includes("LLL") && frames.includes("RRR")) return "左右交替";
    if (left >= .55 * active && right <= .2 * active) return "偏左";
    if (right >= .55 * active && left <= .2 * active) return "偏右";
    return "";
  }

  function hints(evidence, range) {
    if (!evidence?.activity || !range) return {};
    const begin = Math.round(range.start / evidence.step);
    const finish = Math.round(Math.min(evidence.duration, range.end) / evidence.step);
    const frames = evidence.activity.slice(begin, finish);
    const pan = direction(evidence.direction?.slice(begin, finish) || "");
    let different = 0, left = 0, right = 0, stereo = "";
    for (const frame of frames) {
      if (frame === "D") different++;
      if (frame === "L") left++;
      if (frame === "R") right++;
    }
    if (different >= Math.max(3, .25 * frames.length)) stereo = "左右声道的波形持续不同";
    else if (Math.min(left, right) >= Math.max(3, .12 * frames.length)) stereo = "左右两侧交替突出，也可能是同一人声在移动";
    return {pan, stereo};
  }

  function excerpt(api, media, range, channel = "original") {
    const query = new URLSearchParams({start: range.start, channel});
    if (Number.isFinite(range.end)) query.set("end", range.end);
    return api + "/media/" + encodeURIComponent(media) + "/excerpt?" + query;
  }

  return {ranges, hints, excerpt};
})();
