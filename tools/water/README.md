# Water-light texture

`water.html` draws the glaucous water texture behind the React UI with SVG filters only
(Perlin noise lit as a glossy surface, plus thin caustic lines). It is original work, not
taken from any template or photo.

To make the two images in `web/src/assets/`:

1. Render the page at 1920×1200: `node tools/water/shoot.js $PWD/tools/water/water.html water.jpg`
2. Make the pale version by changing the last rect (`id="pale"`) to `opacity="0.76"`,
   then render it the same way to `water-pale.jpg`.
3. Crop 24 px from each edge (the filter fades at the border) and resize to 1600 px wide,
   JPEG quality 80.

Change `seed` on the `feTurbulence` elements for a different pattern, and the gradient
stops for a different tone. Keep ink text at 4.5:1 or more on the result.
