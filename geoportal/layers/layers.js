ol.proj.proj4.register(proj4);
//ol.proj.get("EPSG:32639").setExtent([434989.017331, 3879815.005179, 632263.017331, 4023487.065737]);
var wms_layers = [];


        var lyr_OpenStreetMap_0 = new ol.layer.Tile({
            'title': 'OpenStreetMap',
            'type':'base',
            'opacity': 1.000000,
            
            
            source: new ol.source.XYZ({
            attributions: ' ',
                url: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
            })
        });
var lyr_confidence_map_1 = new ol.layer.Image({
        opacity: 1,
        
    title: 'confidence_map<br />\
    <img src="styles/legend/confidence_map_1_0.png" /> 32<br />\
    <img src="styles/legend/confidence_map_1_1.png" /> 79<br />\
    <img src="styles/legend/confidence_map_1_2.png" /> 94<br />\
    <img src="styles/legend/confidence_map_1_3.png" /> 98<br />\
    <img src="styles/legend/confidence_map_1_4.png" /> 99<br />' ,
        
        
        source: new ol.source.ImageStatic({
            url: "./layers/confidence_map_1.png",
            attributions: ' ',
            projection: 'EPSG:32639',
            alwaysInRange: true,
            imageExtent: [507960.000000, 3936050.000000, 554930.000000, 3965130.000000]
        })
    });
var lyr_landcover_map_2 = new ol.layer.Image({
        opacity: 1,
        
    title: 'landcover_map<br />\
    <img src="styles/legend/landcover_map_2_0.png" /> Water<br />\
    <img src="styles/legend/landcover_map_2_1.png" /> Vegetation<br />\
    <img src="styles/legend/landcover_map_2_2.png" /> Biult_Up<br />\
    <img src="styles/legend/landcover_map_2_3.png" /> Bare land<br />' ,
        
        
        source: new ol.source.ImageStatic({
            url: "./layers/landcover_map_2.png",
            attributions: ' ',
            projection: 'EPSG:32639',
            alwaysInRange: true,
            imageExtent: [507960.000000, 3936050.000000, 554930.000000, 3965130.000000]
        })
    });

lyr_OpenStreetMap_0.setVisible(false);lyr_confidence_map_1.setVisible(true);lyr_landcover_map_2.setVisible(true);
var layersList = [lyr_OpenStreetMap_0,lyr_confidence_map_1,lyr_landcover_map_2];
