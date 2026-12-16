import { cite } from './citations';

const VACATION = { chunk_id: 'ai_course/UA/HR-Paid Vacation.pdf#0', title: 'Paid vacation' };
const VACATION_2 = { chunk_id: 'ai_course/UA/HR-Paid Vacation.pdf#3', title: 'Paid vacation' };
const SICK = { chunk_id: 'ai_course/UA/Sick leave.html#1', title: 'Sick leave' };

describe('cite', () => {
  it('numbers the documents in the order the answer cites them', () => {
    const out = cite('Sick days: 10 [ai_course/UA/Sick leave.html#1]. Vacation: 24 [ai_course/UA/HR-Paid Vacation.pdf#0]'
      + ' [ai_course/UA/HR-Paid Vacation.pdf#3].', [VACATION, VACATION_2, SICK]);

    expect(out.text).toBe('Sick days: 10<sup>1</sup>. Vacation: 24<sup>2</sup><sup>2</sup>.');
    expect(out.sources).toEqual(['Sick leave', 'Paid vacation']);
  });

  it('hides the labels it cannot resolve, as while the answer streams', () => {
    expect(cite('24 days [ai_course/UA/HR-Paid Vacation.pdf#0].').text).toBe('24 days.');
  });

  it('leaves other brackets alone', () => {
    expect(cite('See [the policy](https://example.com) and [1].').text).toBe('See [the policy](https://example.com) and [1].');
  });

  it('lists a cited document the text does not label', () => {
    expect(cite('24 days.', [VACATION]).sources).toEqual(['Paid vacation']);
  });
});
