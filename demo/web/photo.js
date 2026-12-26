// Prepares a photo for the model with the same numbers as Python.
//
// A canvas does not resize like Pillow, and the model was measured with Pillow's bilinear filter. This is
// that filter: a triangle as wide as the reduction, in whole numbers, first across and then down.

export const SIDE = 224;
const PRECISION = 2 ** 22;

/** For each output pixel: the first input pixel and the weights of the next ones. */
function weights(from, to) {
  const scale = from / to;
  const reach = Math.max(scale, 1);
  return Array.from({ length: to }, (_, index) => {
    const center = (index + 0.5) * scale;
    const first = Math.max(0, Math.trunc(center - reach + 0.5));
    const end = Math.min(from, Math.trunc(center + reach + 0.5));
    const raw = Array.from({ length: end - first }, (_, k) =>
      Math.max(0, 1 - Math.abs((first + k - center + 0.5) / reach)));
    const sum = raw.reduce((a, b) => a + b, 0);
    return { first, values: raw.map((value) => Math.trunc(0.5 + (value / sum) * PRECISION)) };
  });
}

/** Resize pixels with `channels` values each. Returns RGB bytes, `side` by `side`. */
export function resize(pixels, width, height, channels, side = SIDE) {
  const across = weights(width, side);
  const down = weights(height, side);
  const half = PRECISION / 2;
  const narrow = new Uint8ClampedArray(side * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < side; x++) {
      const { first, values } = across[x];
      for (let c = 0; c < 3; c++) {
        let sum = half;
        let at = (y * width + first) * channels + c;
        for (let k = 0; k < values.length; k++, at += channels) sum += pixels[at] * values[k];
        narrow[(y * side + x) * 3 + c] = Math.floor(sum / PRECISION);
      }
    }
  }
  const out = new Uint8ClampedArray(side * side * 3);
  for (let y = 0; y < side; y++) {
    const { first, values } = down[y];
    for (let at = 0; at < side * 3; at++) {
      let sum = half;
      for (let k = 0; k < values.length; k++) sum += narrow[(first + k) * side * 3 + at] * values[k];
      out[y * side * 3 + at] = Math.floor(sum / PRECISION);
    }
  }
  return out;
}

/** RGB bytes to the model's input: colors apart, from -1 to 1. */
export function toInput(rgb, side = SIDE) {
  const input = new Float32Array(3 * side * side);
  for (let pixel = 0; pixel < side * side; pixel++) {
    for (let c = 0; c < 3; c++) input[c * side * side + pixel] = rgb[pixel * 3 + c] / 127.5 - 1;
  }
  return input;
}
