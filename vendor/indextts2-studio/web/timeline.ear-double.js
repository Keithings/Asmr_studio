import createStretch from "./timeline.signalsmith.js";

// Render the selected source interval offline so preview and export use the same take.
export async function renderDouble(url, offset, seconds, semitones, gainAt) {
  const sr = 44100, length = Math.round(seconds * sr);
  const ctx = new OfflineAudioContext(1, length, sr);
  const response = await fetch(url);
  if (!response.ok) throw Error("无法读取来源录音");
  const source = await ctx.decodeAudioData(await response.arrayBuffer());
  const first = Math.round(offset * sr);
  if (first >= source.length || first + length > source.length + Math.ceil(sr * 0.006)) {
    throw Error("选择的范围超出了来源录音");
  }
  const mono = new Float32Array(length);
  for (let ch = 0; ch < source.numberOfChannels; ch++) {
    const samples = source.getChannelData(ch).subarray(first, first + length);
    for (let i = 0; i < samples.length; i++) mono[i] += samples[i] / source.numberOfChannels;
  }
  const node = await createStretch(ctx, {numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [1]});
  try {
    await node.addBuffers([mono], [mono.buffer]);
    await node.schedule({output: 0, input: 0, rate: 1, semitones, formantCompensation: true, active: true});
    node.connect(ctx.destination);
    const samples = (await ctx.startRendering()).getChannelData(0);
    // Interpolate the source clip's gain and fades in short blocks.
    const block = 128;
    let gain = gainAt(0);
    let peak = 1;
    for (let from = 0; from < length; from += block) {
      const n = Math.min(block, length - from), next = gainAt((from + n) / sr);
      for (let i = 0; i < n; i++) {
        samples[from + i] *= gain + (next - gain) * i / n;
        peak = Math.max(peak, Math.abs(samples[from + i]));
      }
      gain = next;
    }
    // Project import stores PCM16. Restore any required headroom with clip gain.
    if (peak > 1) for (let i = 0; i < length; i++) samples[i] /= peak;
    const header = new DataView(new ArrayBuffer(44));
    const tag = (at, text) => [...text].forEach((ch, i) => header.setUint8(at + i, ch.charCodeAt(0)));
    tag(0, "RIFF"); header.setUint32(4, 36 + samples.byteLength, true); tag(8, "WAVE");
    tag(12, "fmt "); header.setUint32(16, 16, true); header.setUint16(20, 3, true);
    header.setUint16(22, 1, true); header.setUint32(24, sr, true); header.setUint32(28, sr * 4, true);
    header.setUint16(32, 4, true); header.setUint16(34, 32, true);
    tag(36, "data"); header.setUint32(40, samples.byteLength, true);
    return {blob: new Blob([header.buffer, samples], {type: "audio/wav"}), gainScale: peak};
  } finally {
    node.disconnect();
    node.port.close();
  }
}
