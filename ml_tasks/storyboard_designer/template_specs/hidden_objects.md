### 1. Core Structure & Gameplay Elements:

#### Crisis as the Driving Force

Each scenario should start with a realistic **clear and immediate crisis** that forces the protagonist to act. The
storyline should be **simple and direct**, without unnecessary complexity.

#### Timed Challenge

- The player must **find three specific objects** before the timer runs out.
- The time constraint should have a clear reason (e.g., an intruder approaching, a countdown to discovery, a closing
  opportunity).

### 2. Challenge:

#### Hidden Object Search

- The player can locate up to **three key items**, each with a clear, logical purpose that fits into the plot (decision
  points). It must be very obvious why locating some/all of the items would resolve the crisis.
- Tooltips, hands, or arrows should direct the user where to find the item.

##### Variation: `collect_all`

- Should you choose to create an ad in this variation, the user must find **all three** objects before time runs out
- The objects should be logical and realistic and together, achieve some goal established in the background
- Example: woman must follow trail of clothes leading to cheating partner

##### Variation: `pick_one`

- The user has an option to use/select or not use/select each object they find, before the timer is up. Choosing any
  object should lead to specific scene where the impacts of that choice are clear (prior to failure/win)
- Example: user must pick an object in the room to defend themselves against an intruder.

##### Deciding
- Write explicitly about which variation you pick, specifying it in `thoughts`.

---

### 3. Story & Ad Format:

1. Background - 1-3 scenes establishing a clear crisis that motivates the hidden object search
2. Search Scene - either "collect them all" or "pick one"
3. Result Scene:
    - `pick_one`: THREE scenes describing impact of specific choice. Each leads to one of win/failure.
    - `collect_all`: one scene describing the impact of collecting all the objects
4. Win Scene - if any choices lead to positive outcome (optional - all can lead to negative)
5. Failure Scene - when user makes an incorrect choice (MUST BE THERE FOR ANY VARIATION)
