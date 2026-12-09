var ROI = ee.FeatureCollection('projects/YOUR_PROJECT/assets/YOUR_BUFFERED_ROI').geometry();
var PRODUCT = 'S2';
var EXPORT = false;
var DRIVE_FOLDER = 'CGR_DC_inputs';
var CRS = 'EPSG:32649';
var PALSAR_PRIORITY = [2022, 2021, 2023, 2020, 2024, 2019, 2018];
var DEM_COLLECTION = 'COPERNICUS/DEM/GLO30_2024_1';

function ratio(a, b) {
  return a.divide(b).updateMask(b.neq(0));
}

function nd(image, a, b, name) {
  var x = image.select(a);
  var y = image.select(b);
  return ratio(x.subtract(y), x.add(y)).rename(name);
}

function s2Composite() {
  var bands10 = ['B2', 'B3', 'B4', 'B8'];
  var bands20 = ['B5', 'B6', 'B7', 'B8A', 'B11', 'B12'];
  var bands = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];
  var scenes = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(ROI).filterDate('2022-06-02', '2022-10-01');
  var score = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
  print('S2 scenes before pixel-level screening', scenes.size());
  var sr = scenes.linkCollection(score, ['cs_cdf']).map(function(image) {
    var valid = image.select('cs_cdf').gte(0.55);
    return image.select(bands10).updateMask(valid)
      .addBands(image.select(bands20).updateMask(valid).resample('bilinear'))
      .select(bands).multiply(0.0001);
  }).median();
  var nir = sr.select('B8');
  var red = sr.select('B4');
  var blue = sr.select('B2');
  var ndvi = nd(sr, 'B8', 'B4', 'NDVI');
  var evi = ratio(nir.subtract(red).multiply(2.5),
    nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1)).rename('EVI');
  return sr.addBands(ee.Image([
    ndvi, evi, nd(sr, 'B3', 'B8', 'NDWI'), ndvi.multiply(nir).rename('NIRv'),
    nd(sr, 'B8', 'B11', 'NDMI'), nd(sr, 'B8', 'B12', 'NBR')
  ]));
}

function s1Composite() {
  var scenes = ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(ROI).filterDate('2022-01-01', '2022-12-31')
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'));
  print('S1 scenes before pixel-level screening', scenes.size());
  return scenes.map(function(image) {
    var vv = image.select('VV');
    var vh = image.select('VH');
    var angle = image.select('angle');
    var valid = angle.gt(30.5).and(angle.lt(45.5))
      .and(vv.gt(-30)).and(vv.lt(5)).and(vh.gt(-35)).and(vh.lt(5));
    return image.select(['VV', 'VH']).updateMask(valid);
  }).median();
}

function palsarComposite() {
  var collection = ee.ImageCollection('JAXA/ALOS/PALSAR/YEARLY/SAR_EPOCH')
    .filterBounds(ROI);
  var bands = ['HH', 'HV', 'angle', 'epoch', 'qa'];
  function annual(year) {
    var start = ee.Date.fromYMD(year, 1, 1);
    var raw = ee.Image(collection.filterDate(start, start.advance(1, 'year')).first())
      .select(bands);
    var good = raw.mask().reduce(ee.Reducer.min()).and(raw.select('qa').eq(255))
      .and(raw.select('HH').gt(0)).and(raw.select('HV').gt(0));
    return raw.addBands(raw.select('HH').multiply(0).add(year).toInt16().rename('source_year'))
      .updateMask(good);
  }
  var raw = ee.ImageCollection.fromImages(PALSAR_PRIORITY.slice().reverse().map(annual)).mosaic();
  var hh = raw.select('HH').toDouble().pow(2).multiply(Math.pow(10, -8.3));
  var hv = raw.select('HV').toDouble().pow(2).multiply(Math.pow(10, -8.3));
  var hd = hh.log10().multiply(10).rename('PALSAR_HH_dB');
  var vd = hv.log10().multiply(10).rename('PALSAR_HV_dB');
  var rfdi = ratio(hh.subtract(hv), hh.add(hv)).rename('PALSAR_RFDI');
  var rvi = ratio(hv.multiply(4), hh.add(hv)).rename('PALSAR_RVI_dualpol');
  var base = hd.addBands(ee.Image([
    vd, hd.subtract(vd).rename('PALSAR_HH_minus_HV_dB'),
    vd.subtract(hd).rename('PALSAR_HV_minus_HH_dB'),
    ratio(hh, hv).rename('PALSAR_HH_div_HV_linear'),
    ratio(hv, hh).rename('PALSAR_HV_div_HH_linear'), rfdi, rvi
  ]));
  var year = raw.select('source_year').rename('PALSAR_source_year');
  return base.addBands(ee.Image([
    raw.select('angle').rename('PALSAR_angle'), year,
    year.neq(2022).rename('PALSAR_temporal_filled'),
    year.eq(2022).rename('PALSAR_valid_2022')
  ]));
}

var outputs = {
  S2: {build: s2Composite, scale: 10, name: 'S2_2022_CS055_median'},
  S1: {build: s1Composite, scale: 10, name: 'S1_2022_VV_VH_median'},
  PALSAR2: {build: palsarComposite, scale: 25, name: 'PALSAR2_2022_temporal_fill'},
  DEM: {build: function() {
    return ee.ImageCollection(DEM_COLLECTION).filterBounds(ROI)
      .select('DEM').mosaic().rename('elevation');
  }, scale: 30, name: 'Copernicus_GLO30_elevation'}
};

var spec = outputs[PRODUCT];
var raster = spec.build().clip(ROI).toFloat();
print('Export bands', raster.bandNames());
Map.centerObject(ROI, 7);
Map.addLayer(raster.select(0), {}, spec.name, false);
if (EXPORT) {
  Export.image.toDrive({
    image: raster.unmask(-9999, false),
    description: spec.name,
    folder: DRIVE_FOLDER,
    fileNamePrefix: spec.name,
    region: ROI,
    crs: CRS,
    scale: spec.scale,
    maxPixels: 1e12,
    fileDimensions: 8192,
    fileFormat: 'GeoTIFF',
    formatOptions: {cloudOptimized: true, noData: -9999}
  });
}
