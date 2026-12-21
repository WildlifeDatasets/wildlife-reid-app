# Data Cleaning · Duplicates

The list should answer three questions at a glance. Which copies are in this group? Which media file will remain? Which values will it inherit? Exact groups now support the whole decision on the list, including note editing, linked zoom and confirmation. Older review links remain available for compatibility.

## Current list workflow

Choose a preview to move the green edge. Red edges mark copies that will be removed. Hover over gray metadata to see why it cannot be selected. A typed note follows the group when the selected file changes. Choosing another note replaces the draft. The confirmation shows the edits before any media files are removed.

## Earlier review findings

| Priority | Observed friction | What changed |
| --- | --- | --- |
| High | Two files used a swap link. Five files showed a role badge plus a second selection control. | Each alternative now has one **Keep this one** action. The chosen file is marked **Keeping**. The final confirmation still identifies the file and removal count. |
| High | Returning from a decision opened the pending queue even when the user came from another filter. The last group could point back to the first. | Back to duplicates restores the originating list, filter and page with a group anchor. Previous and Next stop at the queue boundaries. |
| High | Separate metadata panels made reviewers switch between the cards and a second comparison table. | Each card shows highlighted differences first, including detection counts and confidence values, followed by matching fields. |
| High | Reviewers had to scroll past the comparison to confirm a decision or open the note editor. | The note editor and decision buttons sit above the previews. Removal still requires confirmation. |
| High | Identity merge links appeared next to ordinary duplicate decisions. Editing multiple observation fields could repeat the same link. | The list flags identity conflicts. Review group houses the separate merge workflow and one observation editor link when needed. |
| Medium | An old Resume review link could reopen a completed decision. Tasks led out of Data Cleaning. | Both shortcuts were removed. Data cleaning and Review history remain available. |
| Medium | The same status appeared above and inside every group. The footer mixed inspection, dismissal and removal. | Per-group status appears in All. Zoom all sits with the group heading. Dismissal is separated from Review group and confirmation. |
| Medium | Narrow cards cut off the end of filenames and upload names, often the only distinguishing text. | Both wrap. Five-file groups use two columns at 380 pixels, with aligned values within each row. |

## Checks and remaining tradeoffs

- Selecting a source field copies that imported value into the retained media file’s database metadata. Choosing **Not present** removes the field. The original file bytes, generated paths and observation assignments are unchanged by these source choices. Private mode hides and blocks them.
- Tested the Django views and decision logic using an isolated test database. Checked filtered return links, dismissal, subset scope and metadata selection.
- Inspected sanitized five-file layouts in Chrome at 1160 and 380 pixels. Placeholder previews allowed layout and control checks without using the original wildlife images. These checks do not assess image sharpness or physical touchscreen gestures.
- Choosing another keeper in Review group rebuilds the signed preview. The page warns before resetting edited values. The list carries compatible choices into review.
- The list uses green for selected values, as requested. Radio controls expose the selection to assistive technology. A visible checkmark would also help people who have difficulty distinguishing the colors.
- A group can change position as other reviewers resolve matches. The return link restores its page and scrolls to the group if it is still there.
