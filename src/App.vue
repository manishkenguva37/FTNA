<template>
  <div style="max-width:600px;margin:20px auto;padding:16px;font-family:Arial,sans-serif;">
    <h2>Image Blur + FTNA + Replacain</h2>

    <input type="file" accept="image/*" @change="onFileChange" style="margin-bottom:12px;" />

    <div v-if="imgSrc">
      <img :src="imgSrc" alt="preview" style="max-width:100%;margin-bottom:12px;" />
    </div>

    <div v-if="result" style="padding:12px;border:1px solid #e5e7eb;border-radius:4px;background:#fafafa;">
      <div><strong>Blur Score:</strong> {{ result.blurScore }}</div>
      <div><strong>FTNA Score:</strong> {{ result.ftna }}</div>
      <div><strong>Replacain Score:</strong> {{ result.replacain }}</div>
      <div><strong>Decision:</strong> <span :style="{color: result.isBlurry ? 'red' : 'green'}">
        {{ result.isBlurry ? "Blurry" : "Sharp" }}
      </span></div>
    </div>

    <!-- hidden canvas -->
    <canvas ref="canvas" style="display:none;"></canvas>
  </div>
</template>

<script>
export default {
  data() {
    return {
      imgSrc: null,
      result: null,
      BLUR_THRESHOLD: 100
    };
  },

  methods: {
    onFileChange(e) {
      const file = e.target.files && e.target.files[0];
      if (!file) return;

      const reader = new FileReader();
      reader.onload = (ev) => {
        this.imgSrc = ev.target.result;
        setTimeout(() => this.processImage(), 200);
      };
      reader.readAsDataURL(file);
    },

    processImage() {
      const img = new Image();
      img.src = this.imgSrc;
      img.onload = () => {
        const canvas = this.$refs.canvas;
        const ctx = canvas.getContext("2d");

        const w = Math.min(img.width, 512);
        const scale = w / img.width;
        const h = Math.round(img.height * scale);

        canvas.width = w;
        canvas.height = h;

        ctx.drawImage(img, 0, 0, w, h);

        const data = ctx.getImageData(0, 0, w, h);

        const blurScore = this.computeLaplacian(data);
        const { ftna, replacain } = this.computeFFT(data);

        this.result = {
          blurScore: blurScore.toFixed(2),
          ftna: ftna.toFixed(4),
          replacain: replacain.toFixed(4),
          isBlurry: blurScore < this.BLUR_THRESHOLD
        };
      };
    },

    // ------------------- BLUR SCORE (variance of Laplacian) -------------------
    computeLaplacian(img) {
      const { data, width, height } = img;
      const gray = new Float32Array(width * height);

      for (let i = 0, j = 0; i < data.length; i += 4, j++) {
        gray[j] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      }

      let lap = [];
      for (let y = 1; y < height - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
          const idx = y * width + x;
          const val =
            gray[idx - width] +
            gray[idx + width] +
            gray[idx - 1] +
            gray[idx + 1] -
            4 * gray[idx];
          lap.push(val);
        }
      }

      let mean = lap.reduce((a, b) => a + b, 0) / lap.length;
      let variance = lap.reduce((a, b) => a + (b - mean) ** 2, 0) / lap.length;
      return variance;
    },

    // ------------------- PURE JS FFT (1D) -------------------
    nextPow2(n) {
      return 1 << Math.ceil(Math.log2(n));
    },

    fft(real, imag) {
      const n = real.length;
      let j = 0;

      for (let i = 0; i < n; i++) {
        if (i < j) {
          [real[i], real[j]] = [real[j], real[i]];
          [imag[i], imag[j]] = [imag[j], imag[i]];
        }
        let m = n >> 1;
        while (m >= 1 && j >= m) {
          j -= m;
          m >>= 1;
        }
        j += m;
      }

      for (let len = 2; len <= n; len <<= 1) {
        const ang = -2 * Math.PI / len;
        const wrLen = Math.cos(ang);
        const wiLen = Math.sin(ang);

        for (let i = 0; i < n; i += len) {
          let wr = 1, wi = 0;
          const half = len >> 1;

          for (let k = 0; k < half; k++) {
            const xr = real[i + k], xi = imag[i + k];
            const yr = real[i + k + half] * wr - imag[i + k + half] * wi;
            const yi = real[i + k + half] * wi + imag[i + k + half] * wr;

            real[i + k] = xr + yr;
            imag[i + k] = xi + yi;

            real[i + k + half] = xr - yr;
            imag[i + k + half] = xi - yi;

            const tmpR = wr * wrLen - wi * wiLen;
            const tmpI = wr * wiLen + wi * wrLen;
            wr = tmpR;
            wi = tmpI;
          }
        }
      }
    },

    // ------------------- FTNA + Replacain -------------------
    computeFFT(img) {
      const { data, width, height } = img;

      // Take 1D slice from the middle of image
      const y = Math.floor(height / 2);
      const row = [];

      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        row.push(0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]);
      }

      const N = this.nextPow2(row.length);
      const real = new Float64Array(N);
      const imag = new Float64Array(N);

      for (let i = 0; i < row.length; i++) real[i] = row[i];

      this.fft(real, imag);

      const half = N >> 1;
      const mags = [];
      let sum = 0;
      let max = 0;

      for (let i = 0; i < half; i++) {
        const m = Math.sqrt(real[i] * real[i] + imag[i] * imag[i]);
        mags.push(m);
        sum += m;
        if (m > max) max = m;
      }

      const avg = sum / half;

      const start = Math.floor(half * 0.7);
      let high = 0;
      for (let i = start; i < half; i++) high += mags[i];

      const ftna = high / (sum || 1);
      const replacain = max / (avg || 1);

      return { ftna, replacain };
    }
  }
};
</script>
