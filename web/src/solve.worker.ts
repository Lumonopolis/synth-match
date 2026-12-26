import { fitPatch } from "synth-match-core";

self.onmessage = ({ data: { audio, sampleRate, mode, patchName, id } }) => {
  try {
    const result = fitPatch(audio, sampleRate, { mode, patchName, expressive: true, useBank: true });
    self.postMessage({ id, result });
  } catch (error) {
    self.postMessage({ id, error: String(error) });
  }
};
