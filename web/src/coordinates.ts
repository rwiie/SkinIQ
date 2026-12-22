/** "3.0733° N, 101.5185° E", as skiniq.environment.coordinates_label writes it. */
export const coordinatesLabel = (lat: number, lon: number) =>
  `${Math.abs(lat).toFixed(4)}° ${lat >= 0 ? 'N' : 'S'}, ${Math.abs(lon).toFixed(4)}° ${lon >= 0 ? 'E' : 'W'}`
