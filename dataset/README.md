# Dataset

We are making the AnaMeta dataset public, which includes chart dataset and pivot dataset. The following information is included:

+ csv
+ schema info
```json
{
  "schemaID": ...,
  "url": {
    "<tuid>": [
      "<url>",
      ...
    ],
    ...
  },
  "lang": "<lang>",
  "nTables": ...,
}
```
+ datafeature
```json
{
  "tUid": "<tuid>",
  "nColumns": 22,
  "nRows": 20,
  "fields": [
    {
      "name": "<name>",
      "index": 0,
      "type": 3,
      "dataFeatures": {
        "isStringOverlong": false,
        "commonPrefix": 1.0,
        "commonSuffix": 0.15,
        "keyEntropy": 4.321928,
        "charEntropy": 2.69807863,
        "changeRate": 1.0,
        "cardinality": 1.0,
        "major": 0.05,
        "medianLength": 5.0,
        "lengthVariance": 0.0,
        "averageLogLength": 0.0,
        "absoluteCardinality": 20.0,
        "nRows": 20.0
      },
      "cellTypeCounter": {
        "Unknown": 0,
        "String": 0,
        "DateTime": 0,
        "Decimal": 20,
        "Year": 0
      },
      "additionalFeatures": {
        "truncatedHeader": "дата",
        "extractedTokens": "",
        "identifiedTokens": [],
        "isPercent": false,
        "isCurrency": false,
        "translatedHeaders": [
          "дата"
        ],
        "nullRatio": 0.0
      },
      "inHeaderRegion": false,
      "isPercent": false,
      "isCurrency": false,
      "hasYear": true,
      "hasMonth": true,
      "hasDay": true
    },
  ]
}
```
+ labels
```json
{
    "inputs":
    {
        "token_types":[], # shape: col_num
        "segments":[], # shape: col_num 
        "categories":[[]], # shape: col_num, 9 
        "data_characters":[[]], # shape: col_num, 33 
        "mask":[], # shape: col_num
        "field_indices":[], # shape: col_num
    },
    "outputs":[[]], # shape: col_num, 16; [Dim_label, Msr_label, Gby_score, Key_score, Msr_score, Msr_type_subcategory, Msr_type_category, Agg_label_start, Agg_label_end] 
}
```
+ table
```json
{
  "isCross": false,
  "fieldTypes": [
    ...
  ],
  "tUid": "b8878201f7164f58937b79fe577cb7b5.ctable8",
  "sheetName": "травень",
  "tableRange": {
    "firstRow": 3,
    "lastRow": 24,
    "firstColumn": 1,
    "lastColumn": 23
  },
  "nColumns": 22,
  "nRows": 20,
  "fields": [
    {
      "index": 0,
      "name": "Дата",
      "numberFmtId": 189,
      "items": {
        "sharedCells": []
      },
      "aggregationFunc": 0,
      "inHeaderRegion": false,
      "queryTableFieldId": 0
    },
    ...
  ],
  "records": [
    [
      [
        "<type, e.g., n>",
        "<value>"
      ],
    ]
    ...
  ],
  "sharedNumFmts": {
    "188": "0.0",
    "189": "dd/mm/yy",
    "192": "0.0%",
    "193": "#,##0.0",
    "195": "#0.00"
  },
  "numFmtIds": [
    [
        ...
    ],
    ...
  ]
}
```