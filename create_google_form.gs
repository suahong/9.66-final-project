/**
 * Create a draft Google Form and linked response spreadsheet from the
 * seed-42 human_survey.csv stimuli (17 tasks, 51 probability fields).
 *
 * Paste into https://script.google.com/ and run createSurvey once.
 * Each run creates a NEW unpublished form and spreadsheet.
 * Review the draft consent language and sharing settings before publishing.
 */

// Draft only: replace this with your course-approved participant information.
const CONSENT_TEXT = [
  'This is a class research project about how people make predictions from observations.',
  'You will read descriptions of bags and estimate probabilities. Participation is voluntary.',
  'You may stop at any time before submitting by closing the form.',
  '[Before publishing: add approved eligibility, estimated duration, risks, data handling, researcher contact, and any other required consent information.]'
].join('\n\n');

const OBJECTS = {
  associated: ['Toothbrush', 'Toothpaste tube', 'Eraser'],
  neutral: ['Red marble', 'Blue marble', 'Green marble'],
  invented: ['Sug', 'Wim', 'Zan']
};

// Counts copied from human_survey.csv, seed 42, 15 draws per bag.
const AB = [[1,3,11],[8,7,0],[11,3,1],[0,1,14],[6,6,3],[7,6,2]];
const DATA = {
  baseline: [],
  AB: AB,
  AC: AB.map(r => [r[0], r[2], r[1]]),
  mixed: [[5,3,7],[7,4,4],[6,4,5],[7,5,3],[3,6,6],[2,5,8]],
  homogeneous: [[15,0,0],[0,0,15],[0,15,0],[15,0,0],[0,15,0],[0,0,15]]
};

// Preserve CSV order. Three-bag and six-bag stages stay consecutive.
const TRIALS = [
  ['associated','baseline',0],
  ['neutral','baseline',0],
  ['invented','baseline',0],
  ['associated','AB',3],
  ['associated','AB',6],
  ['associated','AC',3],
  ['associated','AC',6],
  ['associated','mixed',6],
  ['associated','homogeneous',6],
  ['neutral','AB',3],
  ['neutral','AB',6],
  ['neutral','mixed',6],
  ['neutral','homogeneous',6],
  ['invented','AB',3],
  ['invented','AB',6],
  ['invented','mixed',6],
  ['invented','homogeneous',6]
];

function createSurvey() {
  validateStimuli();
  const title = 'Making Predictions from Bags';
  // Keep unpublished so you can review the survey and consent first.
  const form = FormApp.create(title, false);
  form.setDescription(CONSENT_TEXT + '\n\n' + [
    'INSTRUCTIONS',
    'Each collection contains bags with three possible types of objects. A bag may contain any combination of those types, and its total number of objects is unknown.',
    'All draws are random and with replacement: after each draw, the object is returned to the same bag.',
    'For every prediction, imagine drawing again from the test bag after observing exactly one object from it.',
    'Some questions provide observations from other bags in the same collection. Unless explicitly described as a follow-up, each question concerns a new, independent collection and a new test bag.',
    'You will make 17 predictions. For each, enter three numbers from 0 to 100 that add up to 100. For example, 50, 30, and 20. Enter numbers only, without percent signs.',
    'There is no feedback during the survey. Please make your own best estimates and do not revise earlier responses after seeing later questions.'
  ].join('\n\n'));
  form.setCollectEmail(false);
  form.setLimitOneResponsePerUser(false);
  form.setAllowResponseEdits(false);
  form.setPublishingSummary(false);
  form.setShuffleQuestions(false);
  form.setProgressBar(true);
  form.setConfirmationMessage('Thank you for participating!');

  form.addCheckboxItem()
    .setTitle('Consent to participate')
    .setChoiceValues(['I have read the information above and voluntarily agree to participate.'])
    .setRequired(true);

  const validation = FormApp.createTextValidation()
    .requireNumberBetween(0, 100)
    .setHelpText('Enter a number between 0 and 100, without a percent sign.')
    .build();

  const key = [['Question', 'Trial ID', 'Semantic condition', 'Pattern',
    'Context bags', 'Object A', 'Object B', 'Object C', 'Test observation',
    'Field A', 'Field B', 'Field C', 'Observed counts (A/B/C per bag)']];

  TRIALS.forEach(([semantic, pattern, n], i) => {
    const q = 'Q' + String(i + 1).padStart(2, '0');
    const objects = OBJECTS[semantic];
    const prev = TRIALS[i - 1];
    const followUp = n === 6 && prev && prev[0] === semantic &&
      prev[1] === pattern && prev[2] === 3;
    const counts = DATA[pattern].slice(0, n);
    const lines = [
      followUp
        ? 'Continue with the SAME collection and SAME test bag as the preceding question. You now have observations from three additional bags.'
        : 'Imagine a NEW, independent collection of bags.',
      'Possible objects: ' + objects.join(', ') + '.'
    ];
    if (n === 0) {
      lines.push('You have not drawn any objects from other bags in this collection.');
    } else {
      lines.push('You randomly drew 15 times with replacement from each of the following ' + n + ' other bags. The numbers are observed counts, not the total contents of the bags.');
      counts.forEach((r, j) => {
        const extra = followUp && j >= 3 ? ' (new observations)' : '';
        lines.push('Bag ' + (j + 1) + extra + ': ' +
          r.map((v,k) => objects[k] + ' = ' + v).join(' | '));
      });
    }
    lines.push(followUp
      ? 'Your only observation from the test bag is still one ' + objects[0].toLowerCase() + '. No additional draws have been made from the test bag.'
      : 'You randomly draw one object from a separate test bag in this collection. It is a ' + objects[0].toLowerCase() + '. You return it to the test bag.');
    lines.push('What is the probability of drawing each type of object NEXT from the test bag? Your three estimates must add up to 100%.');

    form.addPageBreakItem()
      .setTitle('Prediction ' + (i + 1) + ' of ' + TRIALS.length)
      .setHelpText(lines.join('\n\n'));

    const fields = objects.map(obj => q + ' — ' + obj + ' (%)');
    fields.forEach(field => {
      form.addTextItem()
        .setTitle(field)
        .setRequired(true)
        .setValidation(validation);
    });

    key.push([q, [semantic,pattern,n].join('_'), semantic, pattern, n,
      ...objects, objects[0], ...fields, JSON.stringify(counts)]);
  });

  const sheet = SpreadsheetApp.create(title + ' — Responses');
  const codebook = sheet.getSheets()[0];
  codebook.setName('Trial key');
  codebook.getRange(1,1,key.length,key[0].length).setValues(key);
  codebook.setFrozenRows(1);
  codebook.getRange(1,1,1,key[0].length).setFontWeight('bold');
  codebook.autoResizeColumns(1,key[0].length - 1);
  codebook.setColumnWidth(key[0].length, 350);
  form.setDestination(FormApp.DestinationType.SPREADSHEET, sheet.getId());

  const notes = sheet.insertSheet('Analysis notes');
  notes.getRange(1,1,6,2).setValues([
    ['Item','Note'],
    ['Stimuli','human_survey.csv; seed 42; 15 draws per context bag'],
    ['Order','Fixed CSV order; 17 predictions; paired follow-ups consecutive'],
    ['Probability validation','Each field must be 0–100; Google Forms cannot enforce the sum across three separate fields. Check sums before analysis.'],
    ['Exclusion policy','Decide how to handle invalid totals, missing data, and ineligible responses before looking at results.'],
    ['Data privacy','Keep raw participant responses and the linked response spreadsheet private. Do not upload identifying responses to the public GitHub repository.']
  ]);
  notes.setFrozenRows(1);
  notes.getRange(1,1,1,2).setFontWeight('bold');
  notes.setColumnWidth(1,180);
  notes.setColumnWidth(2,650);
  notes.getRange(1,1,6,2).setWrap(true);

  Logger.log('EDIT FORM (unpublished): ' + form.getEditUrl());
  Logger.log('RESPONSE SPREADSHEET: ' + sheet.getUrl());
  Logger.log('Review consent, preview, and publish manually before sharing the responder link.');
  return form.getEditUrl();
}

function validateStimuli() {
  if (TRIALS.length !== 17) throw new Error('Expected 17 prediction tasks.');
  Object.keys(DATA).filter(k => k !== 'baseline').forEach(k => {
    if (DATA[k].length !== 6) throw new Error('Expected six bags: ' + k);
    DATA[k].forEach(r => {
      if (r.length !== 3 || r.some(v => !Number.isInteger(v) || v < 0) ||
          r.reduce((a,b) => a+b,0) !== 15) {
        throw new Error('Invalid observed counts for ' + k);
      }
    });
  });
  const ids = TRIALS.map(r => r.join('_'));
  if (new Set(ids).size !== ids.length) throw new Error('Duplicate trial ID.');
  TRIALS.forEach(([s,p,n]) => {
    if (!OBJECTS[s] || !DATA[p] || ![0,3,6].includes(n) ||
        (p === 'baseline') !== (n === 0)) throw new Error('Invalid trial.');
  });
}
