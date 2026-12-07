/**
 * End-to-end tests in a real browser, against the running frontend and API containers.
 *
 * The API runs with fake models (src/api-service/tests/e2e_app.py): the reader always returns a
 * small Thai menu and the scorer prefers "Pad Thai". Everything else is the real application:
 * nginx, the React app, the upload, the photo checks, the pipeline and the error handling.
 */
import { expect, test, type Page } from '@playwright/test';
import { fileURLToPath } from 'node:url';

const sample = (name: string) =>
  fileURLToPath(new URL(`../../../docs/samples/${name}`, import.meta.url));
const DISH = sample('dish_photo.jpg');
const MENU = sample('menu_photo.png');

const dishInput = (page: Page) => page.getByLabel('Dish photo', { exact: true });
const menuInput = (page: Page) => page.getByLabel('Menu photos', { exact: true });
const findButton = (page: Page) => page.getByRole('button', { name: 'Find my dish' });
const resultCard = (page: Page) => page.getByRole('region', { name: 'Result' });
const matchResponse = (page: Page) =>
  page.waitForResponse((r) => r.url().endsWith('/api/match') && r.request().method() === 'POST');

test.beforeEach(async ({ page }) => {
  await page.goto('/');
});

test('opens ready to use', async ({ page }) => {
  await expect(page.getByText('live', { exact: true })).toBeVisible();
  await expect(page.getByText('Your match will appear here')).toBeVisible();
  await expect(findButton(page)).toBeDisabled();
});

test('matches a dish photo against a menu photo', async ({ page }) => {
  await dishInput(page).setInputFiles(DISH);
  await menuInput(page).setInputFiles(MENU);
  await expect(page.getByText('1 of 5')).toBeVisible();

  const answer = matchResponse(page);
  await findButton(page).click();

  // the loading state while the API works
  await expect(page.locator('button[aria-busy="true"]')).toBeVisible();

  const response = await answer;
  expect(response.status()).toBe(200);
  expect(response.headers()['x-request-id']).toBeTruthy();

  // the result card: the winner, its section and price, the confidence and the runner-up
  const result = resultCard(page);
  await expect(result.getByRole('heading', { name: 'Pad Thai' })).toBeVisible();
  await expect(result.getByText('Noodles', { exact: true })).toBeVisible();
  await expect(result.getByText('120 THB')).toBeVisible();
  await expect(result.getByRole('meter', { name: 'Confidence' })).toBeVisible();
  await expect(result.getByText('Rad Na', { exact: true })).toBeVisible();
  await expect(page.locator('button[aria-busy="true"]')).toHaveCount(0);

  // the menu sheet: every item that was read, with the winner marked
  await page.getByText('See what we read').click();
  await expect(page.getByText('Thai iced tea')).toBeVisible();
  await expect(page.locator('li[aria-current="true"]')).toContainText('Pad Thai');
});

test('shows the error from the API and recovers', async ({ page }) => {
  // a dish photo in the menu slot fails the photo check
  await dishInput(page).setInputFiles(DISH);
  await menuInput(page).setInputFiles(DISH);

  const rejected = matchResponse(page);
  await findButton(page).click();
  expect((await rejected).status()).toBe(422);
  await expect(page.getByRole('alert')).toHaveText("Photo 1 doesn't look like a menu");
  await expect(page.getByText('Your match will appear here')).toBeVisible();

  // the user swaps the photo for a real menu and tries again
  await page.getByRole('button', { name: 'Remove menu photo 1' }).click();
  await menuInput(page).setInputFiles(MENU);
  await findButton(page).click();
  await expect(resultCard(page).getByRole('heading', { name: 'Pad Thai' })).toBeVisible();
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('clears the result when the dish photo is removed', async ({ page }) => {
  await dishInput(page).setInputFiles(DISH);
  await menuInput(page).setInputFiles(MENU);
  await findButton(page).click();
  await expect(resultCard(page).getByRole('heading', { name: 'Pad Thai' })).toBeVisible();

  await page.getByRole('button', { name: 'Remove dish photo' }).click();
  await expect(page.getByText('Your match will appear here')).toBeVisible();
  await expect(findButton(page)).toBeDisabled();
});
