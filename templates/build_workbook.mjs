import fs from 'node:fs/promises';
import path from 'node:path';
import {Workbook, SpreadsheetFile} from '@oai/artifact-tool';

const [specPath, templatePath, previewDir] = process.argv.slice(2);
if (!specPath || !templatePath) throw Error('Usage: node build_workbook.mjs workbook_spec.json template.xlsx [preview_directory]');
const specs = JSON.parse(await fs.readFile(specPath,'utf8'));
const wb = Workbook.create({defaultFont:'Helvetica Neue'});
wb.calculationSettings = {mode:'autoNoTable',iterate:true,iterateCount:100,iterateDelta:0.001};
for (const spec of specs) wb.worksheets.add(spec.name);
const dark='#233B50', light='#336B87', neutral='#F2F2F2';
const col = i => {let s=''; while(i){let j=(i-1)%26;s=String.fromCharCode(65+j)+s;i=Math.floor((i-1)/26);}return s;};
const queued=[];
for (const spec of specs){
  const sh=wb.worksheets.getItem(spec.name);
  sh.showGridLines=false;
  const n=spec.headers.length,end=col(n+1), last=5+spec.rows.length;
  const noteEnd=last+3+spec.notes.length;
  const area=sh.getRange(`B2:${end}${noteEnd}`);
  area.format.font.name='Helvetica Neue';
  area.format.font.size=10;
  area.format.font.color=dark;
  area.format.verticalAlignment='center';
  area.format.rowHeight=14;
  sh.getRange('A:A').format.columnWidth=2.83203125;
  sh.getRange('1:1').format.rowHeight=14;
  sh.getRange('4:4').format.rowHeight=10;
  for(let i=0;i<n;i++) sh.getRange(`${col(i+2)}:${col(i+2)}`).format.columnWidth=spec.widths[i];
  const title=sh.getRange(`B2:${end}2`);title.merge();sh.getRange('B2').values=[[spec.title]];
  title.format.font.size=14;title.format.font.bold=true;title.format.rowHeight=25;
  title.format.borders={bottom:{style:'thin',color:dark}};
  const subtitle=sh.getRange(`B3:${end}3`);subtitle.merge();sh.getRange('B3').values=[[spec.name]];
  subtitle.format.font.color=light;subtitle.format.font.bold=true;subtitle.format.rowHeight=18;
  const header=sh.getRange(`B5:${end}5`);
  header.values=[spec.headers];header.format.fill=neutral;header.format.font.bold=true;header.format.wrapText=true;header.format.rowHeight=30;
  const values=spec.rows.map((r,ri)=>r.map((v,ci)=>{
    if(v && typeof v==='object' && 'formula' in v){queued.push({sh,r:ri+6,c:ci+2,v});return v.value;}
    return v;
  }));
  sh.getRange(`B6:${end}${last}`).values=values;
  for(let i=0;i<n;i++){
    if(spec.formats[i])sh.getRange(`${col(i+2)}6:${col(i+2)}${last}`).setNumberFormat(spec.formats[i]);
  }
  for(const [r,fmts] of Object.entries(spec.row_formats??{})) for(let i=0;i<n;i++) if(fmts[i])sh.getRange(`${col(i+2)}${r}`).setNumberFormat(fmts[i]);
  if(spec.name==='Overview'){
    sh.getRange('B7:C7').format.fill='#E8F0F4';
    sh.getRange('B7:C7').format.font.bold=true;
  }
  if(spec.name==='Comparison'){
    sh.getRange(`C5:C${last}`).format.font.bold=true;
    sh.getRange('B6:F6').format.fill='#E8F0F4';
    sh.getRange('B26:F26').format.fill='#E8F0F4';
  }
  const sources=sh.getRange(`B${last+2}:${end}${last+2}`);
  sources.merge();sh.getCell(last+1,1).values=[['Source: '+spec.source]];
  sources.format.font.color=light;sources.format.font.italic=true;sources.format.wrapText=true;sources.format.rowHeight=34;
  spec.notes.forEach((v,i)=>{
    const row=last+3+i, rng=sh.getRange(`B${row}:${end}${row}`);
    rng.merge();sh.getCell(row-1,1).values=[[v]];rng.format.font.color=light;rng.format.wrapText=true;rng.format.rowHeight=32;
  });
  sh.freezePanes.freezeRows(5);
  sh.printLayout={...sh.printLayout,orientation:'landscape',fitToPage:true,fitToWidth:1,fitToHeight:0};
}
for(const {sh,r,c,v} of queued)sh.getRange(`${col(c)}${r}`).formulas=[[v.formula]];
wb.recalculate();
for(const {sh,r,c,v} of queued){
  const actual=sh.getRange(`${col(c)}${r}`).values[0][0];
  if(typeof actual!=='number'||Math.abs(actual-v.value)>Math.max(1e-8,Math.abs(v.value)*1e-9))throw Error(`Formula mismatch ${sh.name}!${col(c)}${r}: ${actual} vs ${v.value}`);
}
console.log(`Verified ${queued.length} calculated formula cells`);
const summary=await wb.inspect({kind:'sheet',include:'id,name',maxChars:6000}); console.log(summary.ndjson);
if(previewDir){
  await fs.mkdir(previewDir,{recursive:true});
  for(const spec of specs){
    const sh=wb.worksheets.getItem(spec.name);
    const end=col(spec.headers.length+1), bottom=Math.min(5+spec.rows.length+3+spec.notes.length,25);
    const preview=await wb.render({sheetName:sh.name,range:`A1:${end}${bottom}`,scale:0.9,format:'png'});
    await fs.writeFile(path.join(previewDir,spec.name.replaceAll(' ','_')+'.png'),new Uint8Array(await preview.arrayBuffer()));
  }
}
const xlsx=await SpreadsheetFile.exportXlsx(wb);
await xlsx.save(templatePath);
console.log('Exported layout',templatePath);
