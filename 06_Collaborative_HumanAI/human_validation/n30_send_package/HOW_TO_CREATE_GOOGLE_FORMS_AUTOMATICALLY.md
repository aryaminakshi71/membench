# Create The Google Forms Automatically

I cannot create forms directly inside your Google account without your login, but this folder includes an Apps Script that will create all 30 forms for you.

Script:

```text
create_google_forms.gs
```

## Steps

1. Open:

```text
https://script.google.com
```

2. Click `New project`.

3. Delete the starter code.

4. Open this local file:

```text
06_Collaborative_HumanAI/human_validation/n30_send_package/create_google_forms.gs
```

5. Paste the full contents into Apps Script.

6. Click Save.

7. In the function dropdown, choose:

```text
createPaper06Forms
```

8. Click Run.

9. Google will ask for permission. Approve it. The script only creates Google Forms in your Drive.

10. After it finishes, open `Executions` or `Logs`. It prints:

```text
participant_id,edit_url,published_url
```

Use the `published_url` links to send each participant their assigned form.

## Important

Do not send these files to annotators:

```text
answer_key_hidden.csv
master_stimuli_hidden_key.csv
```

Those are only for scoring after responses come back.
