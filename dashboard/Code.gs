// Bind only to S2S Lab. Deploy with access "Only myself".
function onOpen() {
  SpreadsheetApp.getUi().createMenu('S2S').addItem('Open dashboard','panel').addToUi()
}
function panel() {
  SpreadsheetApp.getUi().showSidebar(HtmlService.createHtmlOutputFromFile('Index').setTitle('S2S Lab'))
}
function doGet() {
  return HtmlService.createHtmlOutputFromFile('Index').setTitle('S2S Lab')
    .addMetaTag('viewport','width=device-width,initial-scale=1')
}
function sheet_() {
  const book=SpreadsheetApp.getActiveSpreadsheet()
  if(book) {
    if(book.getName()!=='S2S Lab'||!book.getSheetByName('Lab')) throw Error('Open S2S Lab')
    PropertiesService.getScriptProperties().setProperty('board',book.getId())
    return book
  }
  return SpreadsheetApp.openById(PropertiesService.getScriptProperties().getProperty('board'))
}
function setup(){sheet_()}
function snapshot() {
  const book=sheet_(),lab=book.getSheetByName('Lab'),log=book.getSheetByName('History')
  const end=log.getLastRow(),n=Math.min(100,end-1)
  return {rows:lab.getRange('A1:B32').getDisplayValues(),
    age:Math.floor((Date.now()-new Date('1899-12-30T00:00:00Z').getTime())/1000+19800-Number(lab.getRange('B29').getValue())*86400),
    history:n>0?log.getRange(end-n+1,1,n,9).getDisplayValues():[]}
}
function sendCommand(action,worker,expected) {
  if(!['RUN','PAUSE','STOP','VALIDATE','HALVE_LR','SAVE','RESTORE_BEST'].includes(action))throw Error('Invalid action')
  const lock=LockService.getScriptLock()
  lock.waitLock(5000)
  try {
    const tab=sheet_().getSheetByName('Lab')
    if(tab.getRange('B27').getDisplayValue()!==worker||tab.getRange('B2').getDisplayValue()!==expected)throw Error('Refresh before sending')
    tab.getRange('B2').setValue(action)
    SpreadsheetApp.flush()
  }finally{lock.releaseLock()}
  return snapshot()
}
