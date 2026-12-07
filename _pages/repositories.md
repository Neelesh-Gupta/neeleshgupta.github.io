---
layout: page
permalink: /repositories/
title: Repositories
description: all my public code on GitHub, with a one-line summary of each.
nav: true
nav_order: 4
---

{% if site.data.repositories.github_users %}

## GitHub users

<div class="repositories d-flex flex-wrap flex-md-row flex-column justify-content-between align-items-center">
  {% for user in site.data.repositories.github_users %}
    {% include repository/repo_user.liquid username=user %}
  {% endfor %}
</div>

---

{% if site.repo_trophies.enabled %}
{% for user in site.data.repositories.github_users %}
{% if site.data.repositories.github_users.size > 1 %}

  <h4>{{ user }}</h4>
  {% endif %}
  <div class="repositories d-flex flex-wrap flex-md-row flex-column justify-content-between align-items-center">
  {% include repository/repo_trophies.liquid username=user %}
  </div>

---

{% endfor %}
{% endif %}
{% endif %}

{% if site.data.repositories.repo_groups %}
{% assign owner = site.data.repositories.github_users | first %}

<style>
  .repo-list {
    list-style: none;
    padding-left: 0;
  }
  .repo-list li {
    padding: 0.45rem 0;
    border-bottom: 1px solid var(--global-divider-color);
  }
  .repo-list li:last-child {
    border-bottom: none;
  }
  .repo-list .repo-name {
    font-weight: 600;
  }
</style>

<div class="repo-groups">
{% for group in site.data.repositories.repo_groups %}
  <h2>{{ group.title }} <small class="text-muted">({{ group.repos.size }})</small></h2>
  <ul class="repo-list">
    {% for repo in group.repos %}
      <li>
        <a class="repo-name" href="https://github.com/{{ owner }}/{{ repo.name }}" target="_blank" rel="noopener noreferrer">{{ repo.name }}</a>
        — {{ repo.description }}
      </li>
    {% endfor %}
  </ul>
{% endfor %}
</div>
{% endif %}
