/**
 * ==============================================================================
 * CHHATTISGARH RICE MRV — SATELLITE EXPLORER (SCAFFOLD / UNVALIDATED)
 * ==============================================================================
 * Status: Visualization scaffold only. Does NOT claim validated CH4 tonnage,
 *         14.4M parcel census coverage, or Verra VM0042/VM0051 carbon credits.
 *         Set YOUR_EE_PROJECT_ID below before running in Google Earth Engine.
 * Sources:
 *   - COPERNICUS/S1_GRD (Sentinel-1 IW VV/VH)
 *   - COPERNICUS/S2_SR_HARMONIZED (Sentinel-2 L2A NDVI/SAVI/LSWI)
 *   - GOOGLE/DYNAMICWORLD/V1 (10m crops probability)
 *   - JRC/GSW1_4/GlobalSurfaceWater (permanent water mask)
 *   - FAO/GAUL/2015/level1 (state boundary display)
 * ==============================================================================
 */

var EE_PROJECT_ID = 'YOUR_EE_PROJECT_ID'; // Configure your own GCP EE project

var cgState = ee.FeatureCollection('FAO/GAUL/2015/level1')
  .filter(ee.Filter.eq('ADM1_NAME', 'Chhattisgarh'));
var stateGeom = cgState.geometry();

Map.setCenter(81.63, 21.25, 7);
Map.setOptions('HYBRID');

var year = 2024;
var kharifStart = ee.Date.fromYMD(year, 6, 15);
var kharifEnd = ee.Date.fromYMD(year, 11, 15);

var jrcPermanentWater = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
  .select('occurrence')
  .gt(80)
  .clip(stateGeom);

var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(stateGeom)
  .filterDate(kharifStart, kharifEnd)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'));

var s1FloodFreq = s1.select('VV')
  .map(function(img) { return img.lt(-15.0); })
  .mean()
  .updateMask(jrcPermanentWater.not())
  .clip(stateGeom)
  .rename('flood_frequency');

function maskS2Clouds(image) {
  var qa = image.select('QA60');
  var mask = qa.bitwiseAnd(1 << 10).eq(0).and(qa.bitwiseAnd(1 << 11).eq(0));
  return image.updateMask(mask).divide(10000);
}

var s2Median = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(stateGeom)
  .filterDate(kharifStart, kharifEnd)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 25))
  .map(maskS2Clouds)
  .median()
  .clip(stateGeom);

var savi = s2Median.expression(
  '1.5 * (NIR - RED) / (NIR + RED + 0.5)',
  {'NIR': s2Median.select('B8'), 'RED': s2Median.select('B4')}
).rename('SAVI');

var lswi = s2Median.normalizedDifference(['B8', 'B11']).rename('LSWI');

Map.addLayer(savi, {min: 0.1, max: 0.7, palette: ['#ffffe5', '#addd8e', '#31a354', '#005a32']}, 'Sentinel-2 SAVI (Kharif 2024)', true);
Map.addLayer(lswi, {min: -0.2, max: 0.5, palette: ['#fee8c8', '#fdbb84', '#2b8cbe']}, 'Sentinel-2 LSWI (Kharif 2024)', false);
Map.addLayer(s1FloodFreq, {min: 0.0, max: 0.9, palette: ['#f7fbff', '#6baed6', '#08519c']}, 'Sentinel-1 Flood Frequency (VV < -15 dB)', true);
Map.addLayer(jrcPermanentWater.selfMask(), {palette: ['#03045e']}, 'JRC Permanent Water Mask', false);
Map.addLayer(cgState.style({color: '333333', fillColor: '00000000', width: 2}), {}, 'Chhattisgarh State Boundary', true);

var banner = ui.Panel({
  style: {position: 'bottom-left', padding: '10px 14px', width: '360px', backgroundColor: '#ffffff'}
});
banner.add(ui.Label('Chhattisgarh Rice MRV — Explorer Scaffold (Unvalidated)', {fontWeight: 'bold', fontSize: '13px'}));
banner.add(ui.Label(
  'Displays raw Copernicus S1/S2 & JRC layers only. Rice classification requires ground-reference points; ' +
  'emissions/crediting claims are disabled pending independent validation (see BLOCKERS.md).',
  {fontSize: '11px', color: '#475569'}
));
Map.add(banner);
