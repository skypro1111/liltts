// Plays the chunks of one request while they arrive, each starting on the very sample where the one before it
// ends. One player serves every request of a page; it has no pause, volume or seeking (the finished clip gets
// those from the page's audio element).
//
// `changed`, if given, is called whenever `playing` may have a new value.
function livePlayer(context, changed) {
  "use strict";
  // A source asked to start "now" may start some milliseconds late, and the next chunk, timed from the intended
  // start, would then begin before the first has ended. So nothing is ever scheduled closer than this.
  const LEAD = 0.05;
  const notify = typeof changed === "function" ? changed : () => {};
  const sounding = new Set();     // sources started and not yet ended
  let expecting = false;          // more chunks of the request may come
  let silenced = false;           // the listener stopped the request
  let denied = false;             // the browser refused to start the sound
  let scheduled = 0;              // chunks of the request given a start time
  let due = 0;                    // when the following chunk starts, on the context's clock

  function cut() {
    for (const source of sounding) {
      source.onended = null;
      try { source.stop(); } catch (error) { /* a source that cannot be stopped is already silent */ }
    }
    sounding.clear();
  }

  return {
    get playing() {
      return !silenced && (expecting || sounding.size > 0);
    },

    // A new request. Call it from a click or key handler: browsers start sound only from a user gesture.
    begin() {
      cut();
      expecting = true;
      silenced = false;
      denied = false;
      scheduled = 0;
      due = 0;
      if (context.state !== "running") {
        // Only a rejection counts as a refusal. A context that is merely slow to resume plays what was
        // scheduled as soon as its clock runs.
        try {
          const resumed = context.resume();
          if (resumed && typeof resumed.then === "function") resumed.then(null, () => { denied = true; });
        } catch (error) {
          denied = true;
        }
      }
      notify();
    },

    // One chunk: a float array and its sampling rate. The buffer keeps the chunk's own rate, so a context that
    // runs at another rate resamples on playback.
    add(audio, sampleRate) {
      if (silenced || !audio.length) return;
      const buffer = context.createBuffer(1, audio.length, sampleRate);
      buffer.getChannelData(0).set(audio);
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(context.destination);
      source.onended = () => {
        sounding.delete(source);
        notify();
      };
      // Timed from the sample count, not from the end of the previous source, so chunks abut exactly. A chunk
      // that comes after the previous one has finished starts a moment after its arrival: a pause, no overlap.
      const start = Math.max(due, context.currentTime + LEAD);
      source.start(start);
      due = start + audio.length / sampleRate;
      sounding.add(source);
      scheduled += 1;
    },

    // No more chunks will come. True: the request was heard, is being heard, or was stopped by the listener.
    // False: nothing can sound, and the caller should offer the whole clip another way.
    end() {
      expecting = false;
      const refused = denied && context.state !== "running";
      const heard = silenced || (scheduled > 0 && !refused);
      if (!heard) cut();          // so that nothing starts by itself later
      notify();
      return heard;
    },

    // Silence at once. Chunks of this request that still arrive are dropped; the next begin() lifts that.
    stop() {
      silenced = true;
      expecting = false;
      cut();
      notify();
    },
  };
}
