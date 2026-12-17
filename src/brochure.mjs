// brochure.mjs — the cost case on the page, worked out from the BUYER'S OWN figures (nothing typed in by us): what moving
// planning and simulation rollouts from a rented cloud service onto the machines a team already owns takes off the bill.
//   costCase({ monthlySpend, plannerShare, seats }) → { annual, perSeat, kept } or null on anything that is not a figure
// Pure and total.
const fig = (x, lo, hi) => (typeof x === 'number' && Number.isFinite(x) && x >= lo && x <= hi ? x : null);

export function costCase(input) {
  const i = input && typeof input === 'object' ? input : {};
  const spend = fig(i.monthlySpend, 0, 1e9), share = fig(i.plannerShare, 0, 100), seats = fig(i.seats, 1, 1e6);
  if (spend === null || share === null || seats === null) return null;
  const annual = spend * 12 * share / 100;
  return { annual, perSeat: annual / seats, kept: spend * 12 - annual };
}

export default { costCase };
